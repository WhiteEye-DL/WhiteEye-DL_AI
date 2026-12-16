"""논문 구간 재학습 12개 모델과 대조 실험의 학습 곡선을 한 표 · 한 그림으로 모은다. 학습 · 채점 없음.

9/7~8 은 학습 종료 시점을 고르는 데 쓴 검증 구간이다. 이 표와 그림의 값은 평가 성능이 아니다.
사용: python collect_curves.py <WhiteEye_paper_split_1214 폴더> <출력 폴더>
"""
import csv, hashlib, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
DL, LGB = root / 'runs/d3667f9ac53a3054', root / 'runs/3d575ba7199ebdb9'
def folder(m, s):
    if m == 'lightgbm': return LGB / f'seed_{s}/lightgbm'
    return root / f'seed_44_keep/{m}' if s == 44 else DL / f'seed_{s}/{m}'
NAMES = {'lightgbm': 'LightGBM', 'gat': 'GAT', 'gine': 'GINe', 'gine_gan': 'GINe+GAN', 'head_only': 'C1 head only', 'copy': 'C2 copy', 'interp': 'C3 interpolation'}
rows, curves = [], {}
for s in (42, 43, 44):
    for m in NAMES:
        d = folder(m, s) if m in ('lightgbm', 'gat', 'gine', 'gine_gan') else root / f'controls/seed_{s}/{m}'
        f = d / 'learning_curves.csv'
        if not f.is_file(): print('없음', m, s); continue
        c = [{k: (v if k == 'selected' else float(v)) for k, v in r.items()} for r in csv.DictReader(f.open(encoding='utf-8-sig'))]
        x = 'trees' if m == 'lightgbm' else 'epoch'
        top = max(c, key=lambda r: r['val_ap'])      # 같으면 앞 에폭
        mark = [r for r in c if r['selected'] == 'True']
        b = d / ('best.txt' if m == 'lightgbm' else 'best.pt')
        bank = {r['bank']: r for r in csv.DictReader((d / 'results.csv').open(encoding='utf-8-sig'))} if (d / 'results.csv').is_file() else {}
        ap = next((k for r in bank.values() for k in r if k.lower() in ('ap', 'average_precision', 'val_ap', 'validation_ap')), None)
        rows.append({'모델': NAMES[m], '시드': s, '선택 에폭(트리)': int(top[x]), '종료 에폭(트리)': int(c[-1][x]), '선택 표시 일치': bool(mark) and mark[-1][x] == top[x],
                     '검증 AP 평균(9/7~8, 성능 아님)': round(top['val_ap'], 4), '검증 F1 평균': round(top['val_f1'], 4), '학습 AP': round(top['train_ap'], 4), '검증 손실': round(top['val_loss'], 5),
                     **{f'{k} AP': round(float(bank[k][ap]), 4) if ap and k in bank else '' for k in ('001', '012', '070')},
                     '모델 파일': str(b.relative_to(root)) if b.is_file() else '없음', 'sha256 앞 12자': hashlib.sha256(b.read_bytes()).hexdigest()[:12] if b.is_file() else '', '곡선 파일': str(f.relative_to(root))})
        curves[m, s] = (x, c, top)
with (out / '모델별_시드별_검증표.csv').open('w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
for key, (a, b), label in (('ap', ('train_ap', 'val_ap'), 'AP'), ('f1', ('train_f1', 'val_f1'), 'F1'), ('loss', ('train_loss', 'val_loss'), 'Loss')):
    fig, ax = plt.subplots(4, 3, figsize=(13, 13))
    for i, m in enumerate(('lightgbm', 'gat', 'gine', 'gine_gan')):
        for j, s in enumerate((42, 43, 44)):
            p = ax[i, j]; p.set_title(f'{NAMES[m]}  seed {s}', fontsize=10, loc='left'); p.grid(alpha=.25)
            for side in ('top', 'right'): p.spines[side].set_visible(False)
            if (m, s) not in curves: continue
            x, c, top = curves[m, s]
            p.plot([r[x] for r in c], [r[a] for r in c], color='#8a949e', lw=1.6, label='train sample')
            p.plot([r[x] for r in c], [r[b] for r in c], color='#0b7fa5', lw=1.8, label='validation 9/7-8')
            p.axvline(top[x], color='#d1495b', lw=1, ls='--', label='selected'); p.set_xlabel('trees' if x == 'trees' else 'epoch', fontsize=8)
    ax[0, 0].legend(fontsize=8, frameon=False); fig.suptitle(f'{label} by epoch, paper-split retraining (validation only, not test performance)', fontsize=12, x=.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(out / f'학습곡선_12개모델_{label}.png', dpi=130); plt.close(fig)
for r in rows: print(r['모델'], r['시드'], r['선택 에폭(트리)'], r['종료 에폭(트리)'], r['선택 표시 일치'], r['검증 AP 평균(9/7~8, 성능 아님)'], r['검증 F1 평균'], r['001 AP'], r['012 AP'], r['070 AP'], r['sha256 앞 12자'])
