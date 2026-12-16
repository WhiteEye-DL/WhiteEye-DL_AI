"""Causal account-history features and descriptive statistics for WhiteEye."""

from __future__ import annotations

import csv
import re

import numpy as np
import polars as pl


DAY_MINUTES = 1440
WINDOWS = (60, 1440, 10080)

RAW_COLUMNS = ('timestamp', 'from_bank', 'from_account', 'to_bank', 'to_account',
               'amount_received', 'receiving_currency', 'amount_paid', 'payment_currency',
               'payment_format', 'is_laundering')
RAW_SCHEMA = dict(zip(RAW_COLUMNS, (pl.String, pl.String, pl.String, pl.String, pl.String,
                                   pl.Float64, pl.String, pl.Float64, pl.String, pl.String, pl.UInt8)))
# 표본화 전에 관측 가능한 거래 값으로 정렬한다. tx_id는 관측값이 모두 같은 거래만 구분한다.
TRANSACTION_ORDER = (*RAW_COLUMNS[:-1], 'tx_id')
BEGIN = re.compile(r'^BEGIN LAUNDERING ATTEMPT - ([A-Z-]+)(?::.*)?$')
END = re.compile(r'^END LAUNDERING ATTEMPT - ([A-Z-]+)(?::.*)?$')


class PriorIndex:
    """Timestamp-sorted events per key. Left search excludes every same-minute event."""

    def __init__(self, group, minute, span, amounts=None):
        self.span = span
        keys = group.astype(np.int64) * span + minute
        if amounts is None:
            keys.sort()
            self.keys = keys
            self.prefix = None
        else:
            order = np.argsort(keys, kind='stable')
            self.keys = keys[order]
            self.prefix = amounts[order].astype(np.float64, copy=True)
            sorted_group = self.keys // span
            cuts = np.r_[0, np.flatnonzero(sorted_group[1:] != sorted_group[:-1]) + 1, len(keys)]
            # Reset the sum for every account/currency. Future amounts in another group may not affect it.
            multi = np.flatnonzero(np.diff(cuts) > 1)
            for group_index in multi:
                values = self.prefix[cuts[group_index]:cuts[group_index + 1]]
                np.cumsum(values, out=values)

    def query(self, groups, minute):
        offset = groups.astype(np.int64) * self.span
        first = np.searchsorted(self.keys, offset, side='left')
        end = np.searchsorted(self.keys, offset + minute, side='left')
        return offset, first, end

    def window_start(self, offset, minute, width):
        return np.searchsorted(self.keys, offset + np.maximum(minute - width, 0), side='left')

    def gap(self, minute, first, end):
        out = np.zeros(len(minute), dtype=np.int32)
        seen = end > first
        out[seen] = minute[seen] - (self.keys[end[seen] - 1] % self.span)
        return out

    def window_sum(self, first, start, end):
        result = np.zeros(len(end), dtype=np.float64)
        used = end > start
        result[used] = self.prefix[end[used] - 1]
        subtract = used & (start > first)
        result[subtract] -= self.prefix[start[subtract] - 1]
        return result


def feature_columns(edges, arrays, n_nodes):
    """Yield unscaled history/relationship columns in graph row order."""
    src, dst, minute = (arrays[name] for name in ('src', 'dst', 't'))
    span = int(minute.max()) + 1
    groups = {'src': src, 'dst': dst}
    raw_currency = {'src': edges['payment_currency'].cast(pl.String),
                    'dst': edges['receiving_currency'].cast(pl.String)}
    values = sorted(set(raw_currency['src'].drop_nulls().unique().to_list()) |
                    set(raw_currency['dst'].drop_nulls().unique().to_list()))
    lookup = {value: idx for idx, value in enumerate(values, 1)}
    # This index separates currencies for arithmetic. It is never returned as a model feature.
    ccys = {side: col.replace_strict(lookup, default=0, return_dtype=pl.Int32).fill_null(0).to_numpy()
            for side, col in raw_currency.items()}
    currency_groups = {s: groups[s] * (len(values) + 1) + ccys[s] for s in groups}
    pair = src.astype(np.int64) * n_nodes + dst
    reverse = dst.astype(np.int64) * n_nodes + src
    first_pair = (pl.DataFrame({'pair': pair, 't': minute})
                  .group_by('pair').agg(pl.col('t').min()).select('pair', 't'))
    first_key = first_pair['pair'].to_numpy()
    first_minute = first_pair['t'].to_numpy()

    for direction, side, amount_col in (('out', 'src', 'amount_paid'), ('in', 'dst', 'amount_received')):
        index = PriorIndex(groups[side], minute, span)
        first_nodes = first_key // n_nodes if side == 'src' else first_key % n_nodes
        partners = PriorIndex(first_nodes, first_minute, span)
        for endpoint, nodes in groups.items():
            prefix = f'{endpoint}_{direction}'
            offset, first, end = index.query(nodes, minute)
            yield 'history', f'{prefix}_count_prior', end - first, False
            for w in WINDOWS:
                yield 'history', f'{prefix}_count_{w}m', end - index.window_start(offset, minute, w), False
            yield 'history', f'{prefix}_gap_minutes', index.gap(minute, first, end), False
            yield 'history', f'{prefix}_has_history', end > first, True
            _, pfirst, pend = partners.query(nodes, minute)
            yield 'relation', f'{prefix}_unique_counterparties_prior', pend - pfirst, False
        del index, partners

        amount_index = PriorIndex(currency_groups[side], minute, span, edges[amount_col].to_numpy())
        for endpoint, names in currency_groups.items():
            prefix = f'{endpoint}_{direction}_same_currency_24h'
            offset, first, end = amount_index.query(names, minute)
            start = amount_index.window_start(offset, minute, DAY_MINUTES)
            count = end - start
            known = ccys[endpoint] > 0
            total = amount_index.window_sum(first, start, end)
            total[~known] = 0
            count[~known] = 0
            yield 'history', f'{prefix}_count', count, False
            yield 'history', f'{prefix}_sum', total, False
            mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
            yield 'history', f'{prefix}_mean', mean, False
        del amount_index

    pairs = PriorIndex(pair, minute, span)
    _, first, end = pairs.query(pair, minute)
    yield 'relation', 'pair_count_prior', end - first, False
    yield 'relation', 'pair_gap_minutes', pairs.gap(minute, first, end), False
    yield 'relation', 'pair_has_history', end > first, True
    _, first, end = pairs.query(reverse, minute)
    yield 'relation', 'reverse_pair_count_prior', end - first, False


def build_feature_blocks(edges, arrays, n_nodes):
    # Use per-column temporary buffers rather than creating a full float64 matrix.
    n = edges.height
    output = {'history': np.empty((n, 36), dtype=np.float32),
              'relation': np.empty((n, 8), dtype=np.float32)}
    columns = {'history': [], 'relation': []}
    train = arrays['train_rows']
    for group, name, values, binary in feature_columns(edges, arrays, n_nodes):
        index = len(columns[group])
        if binary:
            output[group][:, index] = values
            columns[group].append({'name': name, 'transform': 'binary'})
            continue
        transformed = np.log1p(values.astype(np.float64))
        gap = name.endswith('_gap_minutes')
        reference = transformed[train]
        if gap:
            # Same-minute events are excluded, so zero is reserved for missing history.
            reference = reference[reference > 0]
        mean = float(reference.mean()) if reference.size else 0.0
        scale = (float(reference.std()) or 1.0) if reference.size else 1.0
        column = output[group][:, index]
        column[:] = (transformed - mean) / scale
        if gap:
            column[values == 0] = 0.0  # Neutral after scaling. The paired flag records absence.
        metadata = {'name': name, 'transform': 'log1p_zscore', 'mean': mean, 'scale': scale}
        if gap:
            metadata.update(fit_on_observed_only=True, missing_value_after_scaling=0.0)
        columns[group].append(metadata)
    for group, data in output.items():
        if len(columns[group]) != data.shape[1] or not np.isfinite(data).all():
            raise ValueError(f'{group} 특성 정의 또는 수치 검증 실패')
    return {f'{group}_features': data for group, data in output.items()}, columns


def pattern_rows(path):
    """Parse official pattern blocks without inferring IDs from line order in the CSV."""
    rows, current, group = [], None, -1
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for number, text in enumerate(stream, 1):
            line = text.strip()
            begin, end = BEGIN.fullmatch(line), END.fullmatch(line)
            if begin and current is None:
                current, group = begin[1], group + 1
            elif end and current == end[1]:
                current = None
            elif line:
                fields = next(csv.reader([line]))
                if current is None or len(fields) != len(RAW_COLUMNS):
                    raise ValueError(f'패턴 블록 형식 오류: {number}행')
                fields[10] = int(fields[10])
                for idx in (5, 7):
                    fields[idx] = float(fields[idx])
                rows.append((*fields, group, current, number))
    if current is not None or not rows:
        raise ValueError('패턴 파일이 비었거나 끝나지 않은 블록이 있습니다.')
    return pl.DataFrame(rows, schema={**RAW_SCHEMA, 'pattern_id': pl.Int32,
                                     'pattern_type': pl.String, '_pattern_row': pl.Int32}, orient='row')


def raw_pattern_metadata(raw, patterns, labels):
    # Match only labels allowed in EDA. Identical ambiguous rows are reported as unassigned.
    allowed = labels.filter(pl.col('is_laundering') == 1)['tx_id'].cast(pl.UInt32)
    keys = list(RAW_COLUMNS[:-1])
    tx = (pl.scan_csv(raw, has_header=False, skip_rows=1, schema=RAW_SCHEMA, row_index_name='tx_id')
          .filter(pl.col('tx_id').is_in(allowed.implode())).select('tx_id', *keys).collect())
    pat = pattern_rows(patterns).filter(pl.col('is_laundering') == 1)
    matches = tx.join(pat.select(*keys, 'pattern_id', 'pattern_type', '_pattern_row'), on=keys)
    unique_pattern_rows = matches.group_by('_pattern_row').agg(pl.col('tx_id').n_unique().alias('n'))
    ambiguous_ids = matches.join(unique_pattern_rows.filter(pl.col('n') > 1), on='_pattern_row', how='semi')['tx_id']
    pairs = (matches.filter(~pl.col('tx_id').is_in(ambiguous_ids.implode()))
             .select('tx_id', 'pattern_id', 'pattern_type').unique())
    metadata = pairs.group_by('tx_id').agg(pl.len().alias('n'), pl.col('pattern_id').first(),
                                          pl.col('pattern_type').first()).filter(pl.col('n') == 1).drop('n')
    return metadata, {'ambiguous_positive_rows': int(matches['tx_id'].n_unique() - metadata.height)}



