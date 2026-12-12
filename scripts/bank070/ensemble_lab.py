"""LightGBM 점수에 딥러닝 점수를 합치면 나아지는가(E15). 새 학습 없이 저장된 점수만 쓴다.

  python scripts/bank070/ensemble_lab.py --out <L01_lab> --data <wk1212_012A>
합치는 식은 1/(60+순위)의 합으로 고정. 기준은 LightGBM 시드 두 개를 합친 것(평균 효과만 있는 대조).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.dl070.data import load_bank070  # noqa: E402

DAYS = (3, 4, 5)
MATES = ["mlp_full", "r0_old", "x6_old_noweek", "x1_noweek", "x8_gine_noweek", "w3_both", "f2_nbr"]


def rrf(*scores):
    return sum(1 / (60 + rankdata(-s)) for s in scores)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--base", default="lgbm_full")
    p.add_argument("--mates", nargs="*", default=MATES)
    p.add_argument("--boot", type=int, default=2000)
    a = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    D = load_bank070(a.data)
    root, rng = Path(a.out) / D.data_version, np.random.default_rng(0)
    y = {d: D.y[D.day == d] for d in DAYS}
    W = {}
    for d in DAYS:
        w = np.zeros((a.boot, len(y[d])))
        for c in (0, 1):
            i = np.flatnonzero(y[d] == c)
            w[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), a.boot)
        W[d] = w

    def load(n):
        f = {tuple(int(v[1:]) for v in q.stem.split("_")): q for q in (root / n).glob("s*_d*.parquet")}
        ss = sorted({s for s, _ in f if all((s, d) in f for d in DAYS)})
        return {(s, d): pl.read_parquet(f[s, d])["score"].to_numpy() for s in ss for d in DAYS}, ss

    def wap(d, s):
        o = np.argsort(-s, kind="stable")
        w, t = W[d][:, o], y[d][o]
        tp, n = np.cumsum(w * t, 1), np.cumsum(w, 1)
        return (np.where(n > 0, tp / np.maximum(n, 1), 0) * w * t).sum(1) / tp[:, -1]

    B, sb = load(a.base)
    two = {(s, d): rrf(B[s, d], B[sb[(i + 1) % len(sb)], d]) for i, s in enumerate(sb) for d in DAYS}
    ap = lambda S, s, d: average_precision_score(y[d], S[s, d])  # noqa: E731
    rows = []
    for m in a.mates:
        M, sm = load(m)
        ss = [s for s in sm if s in sb]
        if len(ss) < 2:
            print(f"건너뜀 {m}: 시드 {len(ss)}")
            continue
        mix = {(s, d): rrf(B[s, d], M[s, d]) for s in ss for d in DAYS}
        T = {k: np.array([[ap(S, s, d) for d in DAYS] for s in ss]) for k, S in (("b", B), ("two", two), ("m", M), ("mix", mix))}
        df = T["mix"] - T["two"]
        boot = np.mean([wap(d, np.mean([rankdata(mix[s, d]) for s in ss], 0)) - wap(d, np.mean([rankdata(two[s, d]) for s in ss], 0))
                        for d in DAYS], 0)
        rows.append({"mate": m, "seeds": len(ss), "ap_mate": T["m"].mean(), "ap_base": T["b"].mean(), "ap_two_base": T["two"].mean(),
                     "ap_mix": T["mix"].mean(), "diff_two": df.mean(), "seed_min": df.mean(1).min(), "seed_max": df.mean(1).max(),
                     **{f"d{d}": v for d, v in zip(DAYS, df.mean(0))}, "lo": np.quantile(boot, .025), "hi": np.quantile(boot, .975),
                     "p": min(1, 2 * min((1 + (boot <= 0).sum()), (1 + (boot >= 0).sum())) / (1 + a.boot))})
    t = pl.DataFrame(rows).sort("p")
    t = t.with_columns(pl.Series("p_holm", np.minimum(1, np.maximum.accumulate(t["p"].to_numpy() * np.arange(len(t), 0, -1)))))
    t.write_csv(Path(a.out) / f"ensemble_{D.bank}.csv")
    for r in t.iter_rows():
        print(r[0], *[round(v, 3) for v in r[1:]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
