"""Score pairing, daily review metrics and presentation outputs."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, f1_score

from experiments.bank_detection.evaluation import best_f1_threshold, rank_order, selected_mask
from experiments.bank_detection.storage import atomic


BUDGETS = (50, 100, 500)
BANDS = ('1–50', '51–100', '101–500', '501+')
TRANSITIONS = ('common_miss', 'added', 'lost', 'common_hit')


def write_csv(path, rows):
    frame = rows if isinstance(rows, pl.DataFrame) else pl.DataFrame(rows, infer_schema_length=None)
    atomic(path, frame.write_csv)


def from_main(folder, bank, split, data, rows):
    """Reindex a saved prediction file by raw ID and compare its full candidate set."""
    file = folder / bank / f'pred_{split}.parquet'
    scores = pl.read_parquet(file)
    keys = pl.DataFrame({'tx_id': data.a['tx_id'][rows], 'day': data.a['day'][rows],
                         'source_label': data.a['y'][rows]}).with_row_index('position')
    if scores.height != keys.height or scores['tx_id'].n_unique() != scores.height:
        raise ValueError(f'Missing or duplicate transaction IDs in {file}')
    scores = scores.with_columns(pl.col('tx_id').cast(keys.schema['tx_id']),
                                 pl.col('day').cast(keys.schema['day']))
    matched = keys.join(scores, on=['tx_id', 'day'], how='left', validate='1:1').sort('position')
    for label in ('is_laundering', 'label', 'y'):
        if label in matched.columns and not np.array_equal(matched[label], matched['source_label']):
            raise ValueError(f'Label mismatch in {file}')
    if 'bank' in matched.columns and not (matched['bank'].cast(pl.String) == bank).all():
        raise ValueError(f'Bank mismatch in {file}')
    values = matched['score'].to_numpy()
    if matched['score'].null_count() or not np.isfinite(values).all():
        raise ValueError(f'Non-finite or unpaired predictions in {file}')
    return values


def bank_metrics(data, scores, bank, seed, model, variant, adopted, epoch):
    target = data.targets[bank]
    threshold = best_f1_threshold(data.a['y'][target['dev']], scores['dev'])
    result = []
    for split, rows in target.items():
        y, tx, day = (data.a[name][rows] for name in ('y', 'tx_id', 'day'))
        values = scores[split]
        ap = float(average_precision_score(y, values))
        f1 = float(f1_score(y, values >= threshold, zero_division=0))
        for k in BUDGETS:
            hits = selected_mask(values, tx, day, k)
            count, reviewed = int(y[hits].sum()), int(hits.sum())
            result.append({'seed': seed, 'bank': bank, 'split': split, 'model': model,
                           'variant': variant, 'adopted': adopted, 'head_epoch': epoch,
                           'k': k, 'AP': ap, 'F1': f1, 'threshold': threshold,
                           'positives': int(y.sum()), 'reviewed': reviewed, 'found': count,
                           'recall': count / int(y.sum()), 'precision': count / reviewed,
                           **{f'found_09_{d+1:02}': int(y[hits & (day == d)].sum()) if d in day else None
                              for d in (5, 6, 7)}})
    return result


def daily_ranks(score, tx, day):
    result = np.empty(len(score), np.int32)
    for value in np.unique(day):
        group = np.flatnonzero(day == value)
        order = group[rank_order(score[group], tx[group])]
        result[order] = np.arange(1, len(order) + 1)
    return result


def transaction_context(data, bank):
    """Match by visible bank-local pair and count earlier timestamps only."""
    a = data.a
    compare = data.targets[bank]['compare']
    positive = compare[a['y'][compare] == 1]
    local = np.flatnonzero(a['view'] == data.manifest['target_codes'][bank])
    source, target = a['src'][local], a['dst'][local]
    ledger = pl.DataFrame({'src': source, 'dst': target, 't': a['t'][local],
                           'lo': np.minimum(source, target), 'hi': np.maximum(source, target)})
    source, target = a['src'][positive], a['dst'][positive]
    context = pl.DataFrame({'tx_id': a['tx_id'][positive], 'src': source, 'dst': target,
                           'tx_minute': a['t'][positive], 'lo': np.minimum(source, target),
                           'hi': np.maximum(source, target)})
    for keys, feature in ((['lo', 'hi'], 'prior_pair'), (['src', 'dst'], 'prior_directed')):
        first = ledger.group_by(keys).agg(pl.col('t').min().alias('first_minute'))
        context = context.join(first, on=keys, how='left', validate='m:1').with_columns(
            (pl.col('first_minute') < pl.col('tx_minute')).alias(feature)).drop('first_minute')
    payment = data.manifest['vocabulary']['payment_format']
    context = context.join(pl.DataFrame({'tx_id': a['tx_id'][positive],
                                        'payment': [('unseen' if code == 0 else payment[code-1])
                                                    for code in a['category'][positive, -1]]}), on='tx_id')
    return {r['tx_id']: r for r in context.select('tx_id', 'payment', 'prior_pair', 'prior_directed').to_dicts()}


def rank_rows(data, rows, base, proposed, context, bank, seed):
    y, tx, day = (data.a[k][rows] for k in ('y', 'tx_id', 'day'))
    first, last = daily_ranks(base, tx, day), daily_ranks(proposed, tx, day)
    for k in BUDGETS:
        if not all(np.array_equal(rank <= k, selected_mask(s, tx, day, k))
                   for rank, s in ((first, base), (last, proposed))):
            raise ValueError('Daily ranking does not reproduce the main experiment order.')
    for i in np.flatnonzero(y):
        tx_id = int(tx[i])
        before, after = int(first[i]), int(last[i])
        item = {'bank': bank, 'seed': seed, 'day': int(day[i]), 'tx_id': tx_id, 'label': 1,
                'gine_score': float(base[i]), 'gan_score': float(proposed[i]),
                'gine_rank': before, 'gan_rank': after, 'rank_gain': before - after,
                'gine_band': BANDS[np.searchsorted([50, 100, 500], before, side='left')],
                'gan_band': BANDS[np.searchsorted([50, 100, 500], after, side='left')]}
        item.update({f'transition_{k}': TRANSITIONS[2 * (before <= k) + (after <= k)] for k in BUDGETS})
        item.update(context[tx_id])
        yield item


def summarize_transitions(rows, fields):
    table = []
    for keys, group in rows.group_by(fields, maintain_order=True):
        delta = group['rank_gain'].to_numpy()
        for k in BUDGETS:
            types = group[f'transition_{k}'].to_numpy()
            result = {name: int((types == name).sum()) for name in TRANSITIONS}
            missed = result['added'] + result['common_miss']
            detected = result['common_hit'] + result['lost']
            table.append(dict(zip(fields, keys), k=k, positive_observations=len(delta), **result,
                              rescue_rate=result['added'] / missed if missed else None,
                              retention_rate=result['common_hit'] / detected if detected else None,
                              net_found=result['added'] - result['lost'], median_rank_gain=float(np.median(delta)),
                              up_rate=float((delta > 0).mean()), down_rate=float((delta < 0).mean()),
                              unchanged_rate=float((delta == 0).mean()), small_group=len(delta) < 5))
    return table


def plot(path, figure):
    atomic(path, lambda p: figure.savefig(p, format='png', dpi=165, bbox_inches='tight'))
    plt.close(figure)


def rank_outputs(out, records):
    rows = pl.DataFrame(records)
    write_csv(out / 'transaction_ranks.csv', rows)
    primary = summarize_transitions(rows, ['bank', 'seed'])
    write_csv(out / 'bank_seed_k.csv', primary)
    for field in ('payment', 'prior_pair', 'prior_directed', 'gine_band'):
        write_csv(out / f'by_{field}.csv', summarize_transitions(rows, ['bank', 'seed', field]))
    moved = pl.any_horizontal([pl.col(f'transition_{k}').is_in(['added', 'lost']) for k in BUDGETS])
    write_csv(out / 'added_and_lost_cases.csv', rows.filter(moved))
    movement = rows.group_by('bank', 'seed', 'gine_band', 'gan_band').len()
    write_csv(out / 'rank_band_movement.csv', movement)
    banks = sorted(rows['bank'].unique())
    fig, axes = plt.subplots(1, len(banks), figsize=(4.3 * len(banks), 4), squeeze=False)
    for ax, bank in zip(axes[0], banks):
        bank_rows = rows.filter(pl.col('bank') == bank)
        for seed in sorted(bank_rows['seed'].unique()):
            subset = bank_rows.filter(pl.col('seed') == seed)
            ax.scatter(subset['gine_rank'], subset['gan_rank'], s=13, alpha=.47, label=f'Seed {seed}')
        limit = max(bank_rows['gine_rank'].max(), bank_rows['gan_rank'].max())
        ax.plot([1, limit], [1, limit], '--', color='.45')
        ax.set(xscale='log', yscale='log', title=f'Bank {bank}', xlabel='GINe daily rank', ylabel='GINe+GAN daily rank')
        ax.legend()
    plot(out / 'rank_scatter.png', fig)
    fig, axes = plt.subplots(1, len(banks), figsize=(4.1 * len(banks), 4), squeeze=False)
    for ax, bank in zip(axes[0], banks):
        totals = rows.filter(pl.col('bank') == bank).group_by('gine_band', 'gan_band').len()
        matrix = np.zeros((4, 4), dtype=int)
        for item in totals.iter_rows():
            matrix[BANDS.index(item[0]), BANDS.index(item[1])] = item[2]
        ax.imshow(matrix, cmap='Blues')
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center', color='white' if matrix[i, j] > matrix.max()/2 else 'black')
        bands = ['1–50', '51–100', '101–500', '501+']
        ax.set(xticks=range(4), yticks=range(4), xticklabels=bands, yticklabels=bands,
               title=f'Bank {bank}', xlabel='GINe+GAN rank band', ylabel='GINe rank band')
        ax.tick_params(axis='x', rotation=30)
    plot(out / 'rank_band_matrix.png', fig)
    lines = ['# 미탐 위험 거래의 순위 변화', '',
             '9/7~8 개발 비교에서 동일 거래의 일별 순위를 대조했다. 작은 순위가 더 높은 조사 우선순위다.',
             '동점은 원본 거래 ID 오름차순을 적용했다. 거래별 표에는 실제 양성만 담았다.', '',
             '| 은행 | 시드 | K | 공통 탐지 | 추가 탐지 | 탐지 손실 | 공통 미탐 | 순증가 | 순위 개선 중앙값 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in primary:
        lines.append(f"| {x['bank']} | {x['seed']} | {x['k']} | {x['common_hit']} | {x['added']} | {x['lost']} | {x['common_miss']} | {x['net_found']} | {x['median_rank_gain']:g} |")
    lines += ['', '관측 범위는 9/1부터 같은 은행에서 확인된 거래다. 거래 시각과 같은 분의 이력은 제외했다.',
              '표본 수가 5 미만인 세부 그룹은 탐색적으로만 해석한다. 여러 시드의 같은 거래를 독립 표본으로 해석하지 않는다.']
    atomic(out / 'report.md', lambda p: p.write_text('\n'.join(lines) + '\n', encoding='utf-8'))


def component_outputs(out, records, qualities):
    full = pl.DataFrame(records, infer_schema_length=None)
    write_csv(out / 'model_bank_seed.csv', full)
    write_csv(out / 'deployed_results.csv', full.filter(pl.col('variant') == 'deployed'))
    write_csv(out / 'diagnostic_results.csv', full.filter(pl.col('variant') == 'diagnostic'))
    dev = full.filter((pl.col('split') == 'compare') & (pl.col('variant') == 'deployed'))
    summary = dev.group_by('bank', 'model', 'k').agg(pl.len().alias('seed_count'),
        *[pl.col(m).mean().alias(f'mean_{m}') for m in ('AP', 'F1', 'recall', 'precision', 'found')]).sort('bank', 'model', 'k')
    write_csv(out / 'summary.csv', summary)
    metrics = ['AP', 'F1', 'recall', 'precision', 'found']
    left = dev.select('bank', 'seed', 'k', 'model', *metrics)
    pairs = []
    for before, after in (('A', 'B'), ('B', 'C'), ('C', 'D'), ('A', 'D')):
        l = left.filter(pl.col('model') == before).drop('model')
        rr = left.filter(pl.col('model') == after).drop('model')
        pair = l.join(rr, on=['bank', 'seed', 'k'], how='inner', validate='1:1', suffix='_after').select(
            'bank', 'seed', 'k', *[(pl.col(f'{m}_after') - pl.col(m)).alias(f'delta_{m}') for m in metrics])
        pairs.extend(dict(x, comparison=f'{after}-{before}') for x in pair.to_dicts())
    if pairs:
        write_csv(out / 'paired_differences.csv', pairs)
        points = pl.DataFrame(pairs).filter((pl.col('k') == 500) & (pl.col('comparison') != 'D-A'))
        banks = sorted(points['bank'].unique())
        fig, axes = plt.subplots(1, len(banks), figsize=(4.3 * len(banks), 4), squeeze=False)
        for ax, bank in zip(axes[0], banks):
            for s, color in zip((42, 43, 44), ('#1976a7', '#cc8223', '#7356a4')):
                part = points.filter((pl.col('bank') == bank) & (pl.col('seed') == s))
                x = [('B-A', 'C-B', 'D-C').index(name) + (s-43)*.08 for name in part['comparison']]
                ax.scatter(x, part['delta_AP'], s=28, color=color, label=f'Seed {s}')
            ax.axhline(0, color='.5', linewidth=.8)
            ax.set(xticks=range(3), xticklabels=['B-A', 'C-B', 'D-C'], title=f'Bank {bank}', ylabel='Paired change in AP')
            ax.legend(fontsize=8)
        plot(out / 'paired_delta_AP.png', fig)
    if qualities:
        quality = pl.concat(qualities, how='vertical')
        write_csv(out / 'embedding_distances.csv', quality)
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
        for ax, metric in zip(axes, ('nearest_positive', 'nearest_normal')):
            for name in ('generated_used', 'generated_rejected', 'real_positive', 'real_normal'):
                values = quality.filter(pl.col('kind') == name)[metric].to_numpy()
                if len(values):
                    ax.hist(values, bins=45, histtype='step', density=True, label=name)
            ax.set(xlabel=f'{metric} distance', ylabel='Density')
            ax.legend(fontsize=8)
        plot(out / 'embedding_quality.png', fig)
    lines = ['# GINe+GAN 구성 요소별 검증', '',
             'A는 GINe, B는 원본 거래 보정층, C는 미탐 위험 양성 복제 보정층, D는 기존 WhiteEye GINe+GAN이다.',
             '모델 선택은 9/6에만 수행했다. 아래는 9/7~8 개발 비교의 시드 평균이며 보정 미채택 시 GINe로 복귀한다.', '',
             '| 은행 | 조건 | 시드 수 | AP | F1 | 하루 K=500 발견 건수 |', '|---|---|---:|---:|---:|---:|']
    for x in summary.filter(pl.col('k') == 500).to_dicts():
        lines.append(f"| {x['bank']} | {x['model']} | {x['seed_count']} | {x['mean_AP']:.6f} | {x['mean_F1']:.6f} | {x['mean_found']:.2f} |")
    lines += ['', '아래 차이는 같은 은행·시드에서 비교해 평균했다. K=500의 발견 건수 차이는 이틀 합이다.', '',
              '| 은행 | 차이 | 시드 수 | AP 개선/동일/하락 | 평균 AP 차이 | 평균 발견 차이 |', '|---|---|---:|---|---:|---:|']
    if pairs:
        values = pl.DataFrame(pairs).filter(pl.col('k') == 500)
        for (bank, comparison), group in values.group_by('bank', 'comparison', maintain_order=True):
            ap = group['delta_AP'].to_numpy()
            direction = f'{int((ap > 0).sum())}/{int((ap == 0).sum())}/{int((ap < 0).sum())}'
            lines.append(f"| {bank} | {comparison} | {len(ap)} | {direction} | {ap.mean():+.6f} | {group['delta_found'].mean():+.2f} |")
    lines += ['', '확인 대상은 보정층 추가(B−A), 미탐 위험 양성 복제(C−B), GAN 생성(D−C)이다.',
              'B의 순위 손실에는 BCE 배치에 이미 사용된 원본 양성을 사용했다. 복제와 GAN의 추가 슬롯 수 및 은행·지급 방식 구성은 같으며, D에서 선택된 에폭을 기존 로그에서 확인했다.',
              '생성 거리의 기준은 지급 방식별 학습 양성의 표준화 분포다. 품질 검사를 통과했다는 사실로 탐지 성능 향상을 판단하지 않는다.']
    atomic(out / 'report.md', lambda p: p.write_text('\n'.join(lines) + '\n', encoding='utf-8'))
