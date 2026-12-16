"""Prepare isolated bank views once and sample historical graph batches on CPU."""

from datetime import datetime
import csv
from pathlib import Path
import shutil
import time

import numpy as np
import polars as pl
import torch

from experiments.bank_detection.data import AMOUNTS, CATEGORIES, HEADER
from experiments.bank_detection.graph import Direction
from experiments.bank_detection.history import RAW_SCHEMA, feature_columns
from experiments.bank_detection.storage import atomic, checksum, identity, read_json, save_json


TARGET_BANKS = ('001', '012', '070')
ORIGIN = datetime(2022, 9, 1)
MINUTES_IN_DAY = 1440
KEY_SPAN = 9 * MINUTES_IN_DAY
FEATURE_COUNT = 52  # 2 amounts, 6 transaction indicators, 36 history, 8 relation


def chronological_views(raw, banks):
    """A transaction is present once in each participating bank's view."""
    with raw.open(encoding='utf-8-sig', newline='') as stream:
        if tuple(next(csv.reader(stream), ())) != HEADER:
            raise ValueError('Expected the unmodified IBM HI-Small CSV header.')
    date = pl.col('timestamp').str.slice(0, 10)
    original = (pl.scan_csv(raw, schema=RAW_SCHEMA, has_header=False, skip_rows=1, row_index_name='tx_id')
                .filter(date.is_between(pl.lit('2022/09/01'), pl.lit('2022/09/08')))
                .with_columns((pl.col('timestamp').str.strptime(pl.Datetime, '%Y/%m/%d %H:%M') - ORIGIN)
                              .dt.total_minutes().cast(pl.Int32).alias('t'))
                .with_columns((pl.col('t') // MINUTES_IN_DAY).cast(pl.Int8).alias('day')).collect())
    if any(original.null_count().row(0)) or not original['is_laundering'].is_in([0, 1]).all():
        raise ValueError('Missing values or invalid labels in the input CSV.')
    names = sorted(set(original['from_bank'].unique()) | set(original['to_bank'].unique()))
    bank_codes = {name: index for index, name in enumerate(names)}
    if any(bank not in bank_codes for bank in banks):
        raise ValueError('An evaluation bank is absent from the original CSV.')
    bank_from = pl.col('from_bank').replace_strict(bank_codes, return_dtype=pl.Int32)
    bank_to = pl.col('to_bank').replace_strict(bank_codes, return_dtype=pl.Int32)
    original = original.with_columns(bank_from.alias('from_code'), bank_to.alias('to_code'),
                                     pl.concat_str('from_bank', 'from_account', separator=':').alias('source'),
                                     pl.concat_str('to_bank', 'to_account', separator=':').alias('destination'))
    train = original['day'].is_between(0, 5)
    vocabulary = {name: sorted(original[name].filter(train).unique().to_list()) for name in CATEGORIES}
    expected = {'train': original.filter(train).select('tx_id', 'is_laundering')}
    for bank in banks:
        code = bank_codes[bank]
        target = original.filter(((pl.col('from_code') == code) | (pl.col('to_code') == code)) & (pl.col('day') >= 6))
        expected[bank] = target.select('tx_id', 'day', 'is_laundering')
    keep = ['tx_id', 't', 'day', 'is_laundering', 'from_code', 'to_code', 'source', 'destination', *CATEGORIES, *AMOUNTS]
    relevant = pl.col('view').is_in([bank_codes[bank] for bank in banks])
    history = pl.col('day') <= 5
    sender = original.select(*keep, pl.col('from_code').alias('view')).filter(relevant | history)
    receiver = (original.filter(pl.col('from_code') != pl.col('to_code'))
                .select(*keep, pl.col('to_code').alias('view')).filter(relevant | history))
    edges = pl.concat((sender, receiver), rechunk=False).sort('t', 'tx_id', 'view')
    return edges, bank_codes, vocabulary, expected


def assert_candidates(edges, groups, target_codes, expected):
    """Target views must contain exactly the official transaction IDs and labels."""
    for split, path in groups.items():
        official = pl.scan_parquet(path).select(pl.col('tx_id').cast(pl.UInt32),
                                                pl.col('is_laundering').cast(pl.UInt8)).collect()
        if official['tx_id'].n_unique() != official.height:
            raise ValueError(f'Duplicate IDs in the team {split} table.')
        keys = ['tx_id', 'is_laundering']
        day_filter = pl.col('day') == 5 if split == 'dev' else pl.col('day') >= 6
        if split == 'dev':
            train = edges.filter(pl.col('day').is_between(1, 4)).select(*keys).unique()
            if train.height != expected['train'].height or expected['train'].join(train, on=keys, how='anti').height:
                raise ValueError('A unique source training transaction is missing from the bank views.')
            if train.join(official, on=keys, how='anti').height:
                raise ValueError('Common training transaction ID or label mismatch.')
        for bank, code in target_codes.items():
            actual = edges.filter((pl.col('view') == code) & day_filter).select(*keys)
            wanted = expected[bank].filter(day_filter).select(*keys)
            if actual.height != wanted.height or wanted.join(actual, on=keys, how='anti').height:
                raise ValueError(f'Missing or duplicate source transactions for {bank}/{split}.')
            if actual.join(official, on=keys, how='anti').height:
                raise ValueError(f'Team candidate or label mismatch for {bank}/{split}.')


def check_split(edges, target_codes, expected, group_train, group_val):
    """학습 · 검증 거래가 원본과 같은지, 팀 후보 표의 정답과 같은지 확인한다."""
    keys = ['tx_id', 'is_laundering']
    train = edges.filter(pl.col('day').is_between(0, 5)).select(*keys).unique()
    if train.height != expected['train'].height or expected['train'].join(train, on=keys, how='anti').height:
        raise ValueError('A unique source training transaction is missing from the bank views.')
    official = pl.concat([pl.scan_parquet(p).select(pl.col('tx_id').cast(pl.UInt32), pl.col('is_laundering').cast(pl.UInt8)).collect()
                          for p in (group_train, group_val)])
    for bank, code in target_codes.items():
        actual = edges.filter((pl.col('view') == code) & (pl.col('day') >= 6)).select(*keys)
        if actual.height != expected[bank].height or expected[bank].select(*keys).join(actual, on=keys, how='anti').height:
            raise ValueError(f'Missing or duplicate source transactions for {bank}.')
        if actual.join(official, on=keys, how='anti').height:
            raise ValueError(f'Team candidate or label mismatch for {bank}.')
    if edges['day'].max() > 7:
        raise ValueError('9/9 이후 거래가 들어옴')


def node_ids(edges, n_banks):
    """Use the pair (view bank, physical account) as the node identity."""
    accounts = pl.concat((edges['source'], edges['destination'])).unique().sort()
    dtype = pl.Enum(accounts)
    bases = (edges['view'].to_numpy().astype(np.int64) * len(accounts))[:, None]
    account = edges.select(pl.col('source', 'destination').cast(dtype).to_physical()).to_numpy()
    physical = bases + account
    keys, first, inverse = np.unique(physical.ravel(), return_index=True, return_inverse=True)
    # First appearance ordering is stable under a chronologically appended future.
    earliest = np.argsort(first)
    ids = np.argsort(earliest)[inverse].reshape(-1, 2).astype(np.int32)
    from_code, to_code, view = (edges[name].to_numpy() for name in ('from_code', 'to_code', 'view'))
    local = np.empty(len(keys), dtype=np.bool_)
    local[ids[:, 0]] = from_code == view
    local[ids[:, 1]] = to_code == view
    node_bank = (keys[earliest] // len(accounts)).astype(np.int32)
    if len(node_bank) and node_bank.max() >= n_banks:
        raise ValueError('Invalid view namespace.')
    return ids, local, node_bank


def write_features(edges, arrays, n_nodes, target):
    """Fit pooled scalers on 9/2–5 and keep the 52 float columns on disk."""
    train = (arrays['day'] >= 0) & (arrays['day'] <= 5)
    matrix = np.lib.format.open_memmap(target, mode='w+', dtype=np.float32, shape=(edges.height, FEATURE_COUNT))
    spec = []

    def write(column, name, raw, binary=False, gap=False):
        if binary:
            matrix[:, column] = raw
            spec.append({'name': name, 'transform': 'identity'})
            return
        values = np.log1p(raw)
        reference = values[train]
        if gap:
            reference = reference[reference > 0]
        center = float(reference.mean()) if len(reference) else 0.
        scale = (float(reference.std()) or 1.) if len(reference) else 1.
        matrix[:, column] = (values - center) / scale
        if gap:
            matrix[raw == 0, column] = 0
        spec.append({'name': name, 'transform': 'log1p_zscore', 'mean': center, 'std': scale})

    for index, name in enumerate(AMOUNTS):
        raw = edges[name].to_numpy()
        if not np.isfinite(raw).all() or (raw < 0).any():
            raise ValueError(f'Invalid amount column {name}.')
        write(index, name, raw)
    time_angle = arrays['t'] % MINUTES_IN_DAY * (2 * np.pi / MINUTES_IN_DAY)
    more = (('sin_time', np.sin(time_angle)), ('cos_time', np.cos(time_angle)),
            ('local_source', edges['view'] == edges['from_code']), ('local_target', edges['view'] == edges['to_code']),
            ('same_bank', edges['from_code'] == edges['to_code']),
            ('cross_currency', edges['payment_currency'] != edges['receiving_currency']))
    for index, (name, values) in enumerate(more, 2):
        write(index, name, np.asarray(values), binary=True)
    position = {'history': 8, 'relation': 44}
    # Store metadata by index: history and relation columns are yielded interleaved.
    columns = {i: value for i, value in enumerate(spec)}
    for block, name, raw, binary in feature_columns(edges, arrays, n_nodes):
        index = position[block]
        write(index, name, raw, binary, name.endswith('_gap_minutes'))
        columns[index] = spec[-1]
        position[block] += 1
    if position != {'history': 44, 'relation': 52} or not np.isfinite(matrix).all():
        raise ValueError('Unexpected feature count or non-finite input values.')
    matrix.flush()
    return [columns[i] for i in range(FEATURE_COUNT)]


def write_index(arrays, n_nodes, folder):
    """Compact time-sorted edge and unique-counterparty history indexes."""
    src, dst, minute = (arrays[name] for name in ('src', 'dst', 't'))
    first = (pl.DataFrame({'src': src, 'dst': dst, 't': minute}).group_by('src', 'dst')
             .agg(pl.col('t').min()))
    for direction, endpoint in enumerate(('dst', 'src')):
        nodes = arrays[endpoint]
        order = np.argsort(nodes, kind='stable').astype(np.int32)
        offsets = np.r_[0, np.bincount(nodes, minlength=n_nodes).cumsum()].astype(np.int32)
        unique_nodes = first[endpoint].to_numpy().astype(np.int64)
        pairs = np.sort(unique_nodes * KEY_SPAN + first['t'].to_numpy())
        first_ptr = np.r_[0, np.bincount(unique_nodes, minlength=n_nodes).cumsum()].astype(np.int32)
        for label, values in (('edge_order', order), ('edge_keys', nodes[order].astype(np.int64) * KEY_SPAN + minute[order]),
                              ('edge_ptr', offsets), ('pair_keys', pairs), ('pair_ptr', first_ptr)):
            np.save(folder / f'{label}_{direction}.npy', values, allow_pickle=False)


def prepare(raw, group_train, group_val, cache, local, banks=TARGET_BANKS):
    study = {'raw': checksum(raw), 'group_train': checksum(group_train), 'group_val': checksum(group_val),
             'schema': 1, 'split': 'paper: train 9/1-6, validation 9/7-8', 'source': checksum(Path(__file__)), 'targets': list(banks)}
    tag = identity(study)[:16]
    local, cache = local / tag, cache / tag
    if (local / 'manifest.json').is_file():
        if not (cache / 'manifest.json').is_file():
            publish_cache(local, cache)
        return BankViews(local)
    if (cache / 'manifest.json').is_file():
        local.mkdir(parents=True, exist_ok=True)
        for path in sorted(cache.glob('*.npy')):
            atomic(local / path.name, lambda p: shutil.copyfile(path, p))
        save_json(local / 'manifest.json', read_json(cache / 'manifest.json'))
        return BankViews(local)
    start = time.monotonic()
    local.mkdir(parents=True, exist_ok=True)
    edges, bank_codes, vocabulary, expected = chronological_views(raw, banks)
    target_codes = {bank: bank_codes[bank] for bank in banks}
    check_split(edges, target_codes, expected, group_train, group_val)
    del expected
    endpoints, local_node, node_bank = node_ids(edges, len(bank_codes))
    arrays = {name: edges[name].to_numpy() for name in ('t', 'day', 'tx_id', 'view')}
    arrays.update(src=endpoints[:, 0], dst=endpoints[:, 1], y=edges['is_laundering'].to_numpy(),
                  local_node=local_node, node_bank=node_bank,
                  weight=np.where(edges['from_code'] == edges['to_code'], 1., .5).astype(np.float32),
                  category=edges.select([pl.col(name).replace_strict(dict(zip(values, range(1, len(values)+1))),
                                                                      default=0, return_dtype=pl.Int16).alias(name)
                                         for name, values in vocabulary.items()]).to_numpy())
    assert np.array_equal(node_bank[arrays['src']], arrays['view'])
    assert np.array_equal(node_bank[arrays['dst']], arrays['view'])
    names = write_features(edges, arrays, len(node_bank), local / 'features.npy')
    del edges
    write_index(arrays, len(node_bank), local)
    for name, values in arrays.items():
        np.save(local / f'{name}.npy', values, allow_pickle=False)
    train = (arrays['day'] >= 0) & (arrays['day'] <= 5)
    raw_id, first, view_counts = np.unique(arrays['tx_id'][train], return_index=True, return_counts=True)
    if len(raw_id) != arrays['weight'][train].sum() or not np.array_equal(arrays['weight'][train][first] * view_counts,
                                                                         np.ones(len(raw_id))):
        raise ValueError('A training transaction has incomplete or misweighted bank views.')
    audit = {'train_banks': int(np.unique(arrays['view'][train]).size),
             'train_views': int(train.sum()), 'train_unique': int(arrays['weight'][train].sum()),
             'train_positive_unique': int(arrays['weight'][train & (arrays['y'] == 1)].sum()),
             'by_target': {bank: {phase: int(((arrays['view'] == code) & day).sum()) for phase, day in
                                  [('dev', arrays['day'] >= 6)]}
                           for bank, code in target_codes.items()}}
    manifest = {**study, 'data_id': tag, 'vocabulary': vocabulary, 'target_codes': target_codes,
                'features': names, 'audit': audit, 'cache_seconds': time.monotonic() - start}
    save_json(local / 'manifest.json', manifest)
    publish_cache(local, cache)
    return BankViews(local)


def publish_cache(local, cache):
    for path in sorted(local.glob('*.npy')):
        if not (cache / path.name).is_file():
            atomic(cache / path.name, lambda p: shutil.copyfile(path, p))
    save_json(cache / 'manifest.json', read_json(local / 'manifest.json'))


class BankViews:
    def __init__(self, folder):
        self.manifest = read_json(folder / 'manifest.json')
        self.a = {p.stem: np.load(p, mmap_mode='r', allow_pickle=False) for p in folder.glob('*.npy')}
        self.category_sizes = [len(self.manifest['vocabulary'][name]) + 1 for name in CATEGORIES]
        day, view = self.a['day'], self.a['view']
        self.train_by_day = {i: np.flatnonzero(day == i) for i in range(0, 6)}
        self.train = np.concatenate(list(self.train_by_day.values()))
        self.targets = {bank: {'dev': np.flatnonzero((view == code) & (day >= 6))}
                        for bank, code in self.manifest['target_codes'].items()}
        self.eye = [np.eye(n, dtype=np.float32) for n in self.category_sizes]

    def tabular(self, rows, one_hot=False):
        category = self.a['category'][rows]
        encoded = [eye[category[:, i]] for i, eye in enumerate(self.eye)] if one_hot else [category.astype(np.float32)]
        return np.column_stack((*encoded, self.a['features'][rows]))

    def batch_graph(self, rows, day, fanout, seed, device):
        a = self.a
        endpoints = np.stack((a['src'][rows], a['dst'][rows]))
        centers = np.unique(endpoints)
        layers = []
        for depth, limit in enumerate(fanout):
            directions = []
            for side, endpoint in enumerate(('src', 'dst')):
                start = a[f'edge_ptr_{side}'][centers]
                end = np.searchsorted(a[f'edge_keys_{side}'], centers.astype(np.int64) * KEY_SPAN + day * MINUTES_IN_DAY)
                degree = end - start
                owner, slot = np.nonzero(np.arange(limit) < degree[:, None])
                nodes, degree = centers[owner], degree[owner]
                lower, upper = degree * slot // limit, degree * (slot + 1) // limit
                # Sampling depends on the view node and day, not the order of the batch.
                hashed = ((nodes.astype(np.uint64) + 1) * 2_654_435_761 + (slot + 1) * 1_013_904_223 +
                          seed * 104_729 + day * 65_537 + (depth * 2 + side) * 257).astype(np.uint64)
                hashed ^= hashed >> 16
                offset = np.where(degree > limit, lower + (hashed % np.maximum(1, upper-lower).astype(np.uint64)), slot)
                ids = a[f'edge_order_{side}'][start[owner] + offset.astype(np.int64)]
                directions.append((np.stack((a[endpoint][ids], nodes)), ids))
            layers.append(directions)
            centers = np.union1d(centers, np.concatenate([edge[0] for edge, _ in directions]))
        ids = np.unique(np.concatenate([ids for parts in layers for _, ids in parts]))
        if (a['day'][ids] >= day).any():
            raise ValueError('A same-day or future edge entered a graph batch.')

        def tensor(values):
            return torch.as_tensor(values, device=device)

        graph_layers = []
        empty = torch.empty(0, device=device, dtype=torch.long)
        for layer in reversed(layers):
            # GAT and GINe consume individual edges and need no parallel-pair grouping.
            graph_layers.append([Direction(tensor(np.searchsorted(centers, edge)), tensor(np.searchsorted(ids, selected)),
                                           empty, empty) for edge, selected in layer])
        cutoff = centers.astype(np.int64) * KEY_SPAN + day * MINUTES_IN_DAY
        profile = [np.searchsorted(a[f'{kind}_keys_{side}'], cutoff) - a[f'{kind}_ptr_{side}'][centers]
                   for kind in ('edge', 'pair') for side in (1, 0)]
        profiles = np.column_stack((a['local_node'][centers], np.log1p(np.column_stack(profile)) / 4)).astype(np.float32)
        age = day * MINUTES_IN_DAY - a['t'][ids]
        attributes = np.column_stack((a['features'][ids, :2], np.log1p(age) / 10)).astype(np.float32)
        return (tensor(np.searchsorted(centers, endpoints)), tensor(profiles), graph_layers,
                tensor(attributes), tensor(a['category'][ids].astype(np.int64)))
