"""원본 행 번호와 시간 분할을 유지하는 개별 은행 전처리."""

import csv
import re
from datetime import datetime

import numpy as np
import polars as pl

from .history import RAW_COLUMNS, RAW_SCHEMA, TRANSACTION_ORDER, build_feature_blocks, raw_pattern_metadata
from .storage import atomic, checksum, identity, read_json, save_json, source_version

HEADER = ('Timestamp', 'From Bank', 'Account', 'To Bank', 'Account', 'Amount Received',
          'Receiving Currency', 'Amount Paid', 'Payment Currency', 'Payment Format', 'Is Laundering')
ORIGIN = datetime(2022, 9, 1)
CATEGORIES = ('payment_currency', 'receiving_currency', 'payment_format')
AMOUNTS = ('amount_paid', 'amount_received')
GROUP_FIELDS = ('group_id', 'pattern_type', 'group_size', 'first_seen_group')


def bank_id(value):
    """CLI와 원본 CSV의 은행 코드에서 앞자리 0을 유지한다."""
    value = f'{value:03d}' if isinstance(value, int) else str(value)
    if re.fullmatch(r'[0-9]+', value) is None:
        raise ValueError('원본의 숫자 문자열 은행 ID가 필요합니다.')
    return value


def bank_edges(raw, bank):
    bank = bank_id(bank)
    with raw.open(encoding='utf-8-sig', newline='') as stream:
        if tuple(next(csv.reader(stream), ())) != HEADER:
            raise ValueError('IBM HI-Small 원본 CSV 헤더가 필요합니다.')
    date = pl.col('timestamp').str.slice(0, 10)
    belongs = (pl.col('from_bank') == bank) | (pl.col('to_bank') == bank)
    edges = (pl.scan_csv(raw, schema=RAW_SCHEMA, has_header=False, skip_rows=1, row_index_name='tx_id')
             .filter(belongs & date.is_between(pl.lit('2022/09/01'), pl.lit('2022/09/08')))
             .with_columns((pl.col('timestamp').str.strptime(pl.Datetime, '%Y/%m/%d %H:%M') - ORIGIN)
                           .dt.total_minutes().cast(pl.Int32).alias('t'))
             .with_columns((pl.col('t') // 1440).alias('day'),
                           pl.concat_str('from_bank', 'from_account', separator=':').alias('source_key'),
                           pl.concat_str('to_bank', 'to_account', separator=':').alias('target_key'))
             .sort(TRANSACTION_ORDER).collect())
    if not edges.height or any(edges[name].null_count() for name in (*RAW_COLUMNS, 't')):
        raise ValueError('선택한 은행의 거래가 없거나 필수 값이 누락됐습니다.')
    if not edges['is_laundering'].is_in([0, 1]).all():
        raise ValueError('이상거래 라벨은 0 또는 1이어야 합니다.')
    if edges['tx_id'].n_unique() != edges.height or not edges.select(belongs.all()).item():
        raise ValueError('은행 관측 범위 또는 거래 ID가 올바르지 않습니다.')
    endpoints = edges.select('source_key', 'target_key').to_numpy().reshape(-1)
    keys, first, inverse = np.unique(endpoints, return_index=True, return_inverse=True)
    ordered_keys = np.argsort(first)
    inverse = np.argsort(ordered_keys)[inverse].reshape(-1, 2).astype(np.int32)
    keys = keys[ordered_keys]
    arrays = {'src': inverse[:, 0], 'dst': inverse[:, 1],
              't': edges['t'].to_numpy(), 'day': edges['day'].to_numpy(), 'tx_id': edges['tx_id'].to_numpy(),
              'y': edges['is_laundering'].to_numpy(), 'local_node': np.char.startswith(keys.astype(str), f'{bank}:')}
    return edges, arrays


def fit_inputs(edges, arrays, train):
    if not len(train):
        raise ValueError('9/2~5에 학습 거래가 없습니다.')
    raw = edges.select(AMOUNTS).to_numpy()
    if not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError('거래 금액이 유한한 0 이상의 값이어야 합니다.')
    logged = np.log1p(raw)
    mean, scale = logged[train].mean(0), logged[train].std(0)
    scale[scale == 0] = 1.0
    amount = ((logged - mean) / scale).astype(np.float32)
    vocabs, category = {}, []
    for name in CATEGORIES:
        vocab = sorted(edges[name][train].unique().to_list())
        vocabs[name] = vocab
        category.append(edges[name].replace_strict(
            dict(zip(vocab, range(1, len(vocab) + 1))), default=0, return_dtype=pl.Int32).to_numpy())
    history, history_spec = build_feature_blocks(edges, {**arrays, 'train_rows': train},
                                                 len(arrays['local_node']))
    extra = np.column_stack((
        np.sin(arrays['t'] % 1440 * (2 * np.pi / 1440)),
        np.cos(arrays['t'] % 1440 * (2 * np.pi / 1440)),
        arrays['local_node'][arrays['src']], arrays['local_node'][arrays['dst']],
        (edges['from_bank'] == edges['to_bank']).to_numpy(),
        (edges['payment_currency'] != edges['receiving_currency']).to_numpy(),
    )).astype(np.float32)
    return {'amount': amount, 'category': np.stack(category, axis=1), 'extra': extra, **history}, {
        'amount_input': list(AMOUNTS), 'amount_log_mean': mean.tolist(), 'amount_log_scale': scale.tolist(),
        'vocab': vocabs, 'history': history_spec,
        'basic_extra': ['sin_time', 'cos_time', 'local_source', 'local_target', 'same_bank', 'cross_currency'],
        'fit_days': [1, 2, 3, 4],
    }


def attach_groups(frame, raw, patterns, group_tables):
    """그룹 속성은 평가 테이블에서만 유지한다."""
    if group_tables:
        tables = []
        for file in group_tables:
            source = pl.read_parquet(file)
            select = ['tx_id', 'is_laundering', *(name for name in GROUP_FIELDS if name in source.columns)]
            tables.append(source.select(select).with_columns(pl.col('tx_id').cast(pl.UInt32),
                                                           pl.col('is_laundering').cast(pl.UInt8)))
        labels = pl.concat(tables, how='diagonal_relaxed')
        if labels['tx_id'].n_unique() != labels.height:
            raise ValueError('평가 메타데이터에 중복 거래 ID가 있습니다.')
        label_check = frame.select('tx_id', 'is_laundering').join(labels.select('tx_id', 'is_laundering'),
                                                                  on='tx_id', how='inner', suffix='_ref')
        if (label_check['is_laundering'] != label_check['is_laundering_ref']).any():
            raise ValueError('공통 평가 파일과 원본의 라벨이 다릅니다.')
        expected = frame.filter(pl.col('day') >= 5).height
        labelled = label_check.join(frame.filter(pl.col('day') >= 5).select('tx_id'), on='tx_id').height
        if labelled != expected:
            raise ValueError('제공한 공통 평가 파일이 은행의 모든 검증·비교 거래를 포함해야 합니다.')
        return frame.join(labels.drop('is_laundering'), on='tx_id', how='left', maintain_order='left')
    if patterns:
        meta, _ = raw_pattern_metadata(raw, patterns, frame.select('tx_id', 'is_laundering'))
        meta = meta.rename({'pattern_id': 'group_id'})
        meta = meta.with_columns(pl.len().over('group_id').alias('group_size'))
        return frame.join(meta, on='tx_id', how='left', maintain_order='left')
    return frame


def prepare(raw, bank, cache_root, patterns=None, group_tables=()):
    bank = bank_id(bank)
    spec = {'csv_sha256': checksum(raw), 'bank': bank,
            'patterns_sha256': checksum(patterns) if patterns else None,
            'group_tables_sha256': sorted(checksum(p) for p in group_tables),
            'implementation': {k: v for k, v in source_version().items() if k in ('data.py', 'history.py')}}
    key = identity(spec)
    folder = cache_root / f'bank_{bank}_{key[:14]}'
    if (folder / 'manifest.json').is_file():
        return BankData(folder)
    edges, arrays = bank_edges(raw, bank)
    train = np.flatnonzero((arrays['day'] >= 1) & (arrays['day'] <= 4))
    features, transforms = fit_inputs(edges, arrays, train)
    if not all(np.isfinite(x).all() for x in features.values()):
        raise ValueError('전처리 결과에 NaN/inf가 있습니다.')
    frame = edges.select('tx_id', 'day', 'is_laundering', 'payment_format').with_columns(
        pl.Series('src', arrays['src']), pl.Series('dst', arrays['dst']),
        (edges['from_bank'] == edges['to_bank']).alias('same_bank'),
        (edges['payment_currency'] != edges['receiving_currency']).alias('cross_currency'))
    frame = attach_groups(frame, raw, patterns, group_tables)
    if not np.array_equal(frame['tx_id'].to_numpy(), arrays['tx_id']):
        raise ValueError('평가 테이블의 거래 순서가 바뀌었습니다.')
    phases = {'history': arrays['day'] == 0, 'train': np.isin(arrays['day'], [1, 2, 3, 4]),
              'dev': arrays['day'] == 5, 'compare': arrays['day'] >= 6}
    stats = {name: {'rows': int(mask.sum()), 'positive': int(arrays['y'][mask].sum())}
             for name, mask in phases.items()}
    for name in ('train', 'dev', 'compare'):
        if not stats[name]['rows']:
            raise ValueError(f'{name} 거래가 없습니다.')
    for name in ('train', 'dev'):
        if not 0 < stats[name]['positive'] < stats[name]['rows']:
            raise ValueError(f'{name}에는 양성과 음성이 모두 필요합니다.')
    outputs = {**arrays, **features}

    def write_arrays(path):
        with path.open('wb') as stream:
            np.savez(stream, **outputs)

    atomic(folder / 'arrays.npz', write_arrays)
    atomic(folder / 'evaluation.parquet', frame.write_parquet)
    save_json(folder / 'manifest.json', {'data_id': key, **spec, 'stats': stats, 'transforms': transforms,
              'node_count': len(arrays['local_node']), 'group_size_scope': (
                  'team_full_graph' if group_tables else 'visible_bank_rows' if patterns else None),
              'artifacts': {name: checksum(folder / name) for name in ('arrays.npz', 'evaluation.parquet')}})
    return BankData(folder)


class BankData:
    def __init__(self, folder):
        self.folder = folder
        self.manifest = read_json(folder / 'manifest.json')
        for name, digest in self.manifest['artifacts'].items():
            if checksum(folder / name) != digest:
                raise ValueError(f'저장된 전처리 파일 검증 실패: {name}')
        with np.load(folder / 'arrays.npz', allow_pickle=False) as saved:
            self.a = dict(saved)
        self.evaluation = pl.read_parquet(folder / 'evaluation.parquet')
        self.category_sizes = [len(self.manifest['transforms']['vocab'][name]) + 1 for name in CATEGORIES]
        day = self.a['day']
        self.rows = {'train': np.flatnonzero((day >= 1) & (day <= 4)), 'dev': np.flatnonzero(day == 5),
                     'compare': np.flatnonzero(day >= 6)}

    def tabular(self, rows, features='relations', one_hot=False):
        a = self.a
        numeric = [a['amount'][rows], a['extra'][rows]]
        if features in ('history', 'relations'):
            numeric.append(a['history_features'][rows])
        if features == 'relations':
            numeric.append(a['relation_features'][rows])
        codes = a['category'][rows]
        categorical = ([np.eye(size, dtype=np.float32)[codes[:, i]] for i, size in enumerate(self.category_sizes)]
                       if one_hot else [codes.astype(np.float32)])
        return np.concatenate([*categorical, *numeric], axis=1)
