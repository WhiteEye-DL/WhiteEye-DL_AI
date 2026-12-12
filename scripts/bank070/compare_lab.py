"""원인 분석 실험의 짝 비교 — 가설 등록부의 판단 기준을 그대로 계산한다.

  python scripts/bank070/compare_lab.py --out <L01_lab> --data <wk1212_012A> --pairs configs/dl_lab_pairs.yaml
- 시드마다 세 검증일(9/4 · 9/5 · 9/6) AP 를 평균하고 같은 시드끼리 뺀다.
- 표본 흔들림: 시드별 점수 순위를 평균한 뒤, 검증일마다 양성 · 음성을 따로 다시 뽑아(짝지은 부트스트랩) 차이의 95% 범위를 구한다.
- 판정: 지지 = 평균 차이 ≥ 0.05, 모든 시드에서 양수, 세 날 중 두 날 이상 양수. 반대 = 같은 조건의 음수. 기각 = |평균| < 0.05 이거나 방향이 섞임.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.dl070.data import load_bank070  # noqa: E402

DAYS = (3, 4, 5)


def ap_matrix(y, S, W=None):
    """S [조건, 행] 점수의 AP. W [반복, 행] 가중치가 있으면 반복마다(동점은 순위 평균 점수라 드물다고 보고 순서대로 처리)."""
    out = []
    for s in S:
        o = np.argsort(-s, kind="stable")
        w = np.ones((1, len(y))) if W is None else W[:, o]
        tp = np.cumsum(w * y[o], 1)
        n = np.cumsum(w, 1)
        out.append((np.where(n > 0, tp / np.maximum(n, 1), 0) * w * y[o]).sum(1) / tp[:, -1])
    return np.array(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--pairs", default=str(ROOT / "configs/dl_lab_pairs.yaml"))
    p.add_argument("--boot", type=int, default=2000)
    a = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    D = load_bank070(a.data)
    root = Path(a.out) / D.data_version
    cache = {}

    def load(n):
        if n not in cache:
            r = [json.loads(f.read_text("utf-8")) for f in (root / n).glob("s*_d*.json")]
            ap = {(x["seed"], x["val_day"]): x["ap"] for x in r}
            seeds = sorted({s for s, _ in ap if all((s, d) in ap for d in DAYS)})
            cache[n] = ap, seeds
        return cache[n]

    def avg_rank(n, d, seeds):
        return np.mean([rankdata(pl.read_parquet(root / n / f"s{s}_d{d}.parquet")["score"].to_numpy()) for s in seeds], 0)

    rng, W = np.random.default_rng(0), {}
    for d in DAYS:
        y = (D.y[D.day == d] == 1).astype(float)
        w = np.zeros((a.boot, len(y)))
        for c in (0.0, 1.0):
            i = np.flatnonzero(y == c)
            w[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), a.boot)
        W[d] = y, w
    rows = []
    for fam, pairs in yaml.safe_load(Path(a.pairs).read_text("utf-8")).items():
        for x, b in pairs:
            (ax, sx), (ab, sb) = load(x), load(b)
            s = [k for k in sx if k in sb]
            if len(s) < 2:
                print(f"건너뜀 {x} - {b}: 함께 끝난 시드 {len(s)}")
                continue
            M = np.array([[ax[k, d] - ab[k, d] for d in DAYS] for k in s])
            boot = []
            for d in DAYS:
                y, w = W[d]
                A = ap_matrix(y, np.stack([avg_rank(x, d, s), avg_rank(b, d, s)]), w)
                boot.append(A[0] - A[1])
            boot = np.mean(boot, 0)
            m, sd, dd = M.mean(), M.mean(1), M.mean(0)
            v = "미결"
            if abs(m) < 0.05 or min((sd > 0).sum(), (sd < 0).sum()) > len(s) // 4:
                v = "기각"
            for sg, t in ((1, "지지"), (-1, "반대")):
                if sg * m >= 0.05 and (sg * sd > 0).all() and (sg * dd > 0).sum() >= 2:
                    v = t
            rows.append({"family": fam, "x": x, "base": b, "seeds": len(s), "ap_x": np.mean([ax[k, d] for k in s for d in DAYS]),
                         "ap_base": np.mean([ab[k, d] for k in s for d in DAYS]), "diff": m, "seed_min": sd.min(), "seed_max": sd.max(),
                         **{f"d{d}": dd[i] for i, d in enumerate(DAYS)}, "boot_lo": np.quantile(boot, .025), "boot_hi": np.quantile(boot, .975), 
                         "p_boot": min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()) + 1 / a.boot), "verdict": v})
    d = pl.DataFrame(rows)
    out = []
    for g in d.partition_by("family", maintain_order=True):           # Holm: 같은 가설 묶음 안에서 부트스트랩 p 를 보정
        q, n = g["p_boot"].to_numpy(), len(g)
        o, adj = np.argsort(q), np.empty(n)
        adj[o] = np.minimum(1, np.maximum.accumulate(q[o] * (n - np.arange(n))))
        out.append(g.with_columns(pl.Series("p_holm", adj)))
    d = pl.concat(out)
    d.write_csv(Path(a.out) / f"pairs_{D.bank}.csv")
    with pl.Config(tbl_rows=200, tbl_cols=20, tbl_width_chars=220, float_precision=3):
        print(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
