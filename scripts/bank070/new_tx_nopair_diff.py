"""012 사후 탐색: 거래쌍 3열을 뺀 LightGBM(N1)과 T03 · T02의 짝 비교. 시드 평균 AP 차이, 일별 층화 부트스트랩(거래만 / 거래+시드).
사용: PYTHONPATH=src python -B scripts/bank070/new_tx_nopair_diff.py --data <wk1212_012A> --extra outputs/day1214 --out <폴더>"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from whiteeye.baselines import bank070 as T  # noqa: E402

ap = argparse.ArgumentParser()
for x in ("data", "extra", "out"):
    ap.add_argument(f"--{x}", type=Path, required=True)
a = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
f = (pl.read_parquet(a.data / "features.parquet", columns=["tx_id", "day", "payment_format_code", "pair_cnt", "pair_rev_cnt"]).join(pl.read_parquet(a.data / "labels.parquet"), on="tx_id")
     .with_columns(pl.col("tx_id").cast(pl.Int64)).sort("tx_id"))
P = {"T03": ROOT / "outputs/wk1212_012/T03-rel", "N1": a.extra / "nopair012/N1-nopair", "T02": ROOT / "outputs/wk1212_012/T02-hist"}
rows = []
for g, (lo, hi) in {"내부검증 9/6": (5, 5), "평가 9/7~8": (6, 7)}.items():
    e = f.filter(pl.col("day").is_between(lo, hi))
    y, day, tx = (e[c].to_numpy() for c in ("is_laundering", "day", "tx_id"))
    S = {m: [e.select("tx_id").join(pl.read_parquet(f"{p}_s{s}/scores.parquet"), on="tx_id", how="left", maintain_order="left")["score"].to_numpy() for s in (42, 43, 44)] for m, p in P.items()}
    W = T.day_bootstrap_weights(day, 2000, 2026)
    B = {m: np.array([[b.ap(w) for w in W] for b in (T.BootMetric(y, s, day, tx) for s in v)]) for m, v in S.items()}
    pick = np.random.default_rng(7).integers(0, 3, (2000, 3))
    for x, c in (("N1", "T03"), ("N1", "T02"), ("T03", "T02")):
        d = B[x] - B[c]
        per = [average_precision_score(y, i) - average_precision_score(y, j) for i, j in zip(S[x], S[c])]
        q = lambda z: [round(float(v), 4) for v in np.quantile(z, [.025, .975])]  # noqa: E731
        rows.append({"표기": "사후 탐색", "구간": g, "비교": f"{x} − {c}", "AP차": round(float(np.mean(per)), 4), "시드별": " / ".join(f"{v:+.3f}" for v in per),
                     "거래부트95%": str(q(d.mean(0))), "거래+시드부트95%": str(q(np.stack([d[pick[b], b].mean() for b in range(2000)])))})
    z = (np.nan_to_num(e["pair_cnt"].to_numpy(), nan=0) == 0) & (e["pair_rev_cnt"].fill_null(0).to_numpy() == 0)
    for m, v in S.items():
        rows.append({"표기": "사후 탐색", "구간": g, "비교": f"{m}: 쌍이력·반대방향 이력이 모두 0인 거래 안", "거래": int(z.sum()), "양성": int(y[z].sum()), "AP차": None, "시드별": " / ".join(f"{average_precision_score(y[z], s[z]):.3f}" for s in v)})
pl.DataFrame(rows, infer_schema_length=None).write_csv(a.out / "t2l_nopair_diff.csv", include_bom=True)
for r in rows:
    print(r)
