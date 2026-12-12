"""조건마다 무작위보다 나은지 검정한다 — 점수는 그대로 두고 양성의 위치만 날짜 안에서 무작위로 바꾼다.

  python scripts/bank070/random_lab.py --out <L01_lab> --data <wk1212_070A> [--draws 2000]
- 통계량 = 시드 · 세 검증일 AP 평균. 같은 무작위 위치를 모든 시드와 조건에 쓰므로 시드 · 조건 사이의 닮음이 그대로 반영된다.
- p_max = 무작위에서 **모든 조건 중 최댓값**이 관측값 이상인 비율(여러 조건을 함께 본 것을 보정).
- 조건마다 AP 크기가 비슷한 은행(070)에서만 p_max 를 해석한다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.dl070.data import load_bank070  # noqa: E402

DAYS = (3, 4, 5)


def ap_from_rank(r: np.ndarray) -> np.ndarray:
    """r [..., 양성 수]: 양성의 순위(1 = 가장 높음). 동점은 호출 전에 무작위로 깬다."""
    r = np.sort(r, -1)
    return (np.arange(1, r.shape[-1] + 1) / r).mean(-1)


def test(R: dict, y: dict, draws: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """R[(조건, 날)] = [시드, 행] 순위. 반환: 관측 [조건], 무작위 [조건, 반복]."""
    names = sorted({n for n, _ in R})
    obs = np.array([np.mean([ap_from_rank(R[n, d][:, y[d] == 1]).mean() for d in y]) for n in names])
    null = np.zeros((len(names), draws))
    for d in y:
        k, n = int((y[d] == 1).sum()), len(y[d])
        pos = np.stack([rng.choice(n, k, replace=False) for _ in range(draws)])
        for i, nm in enumerate(names):
            null[i] += ap_from_rank(R[nm, d][:, pos]).mean(0) / len(y)
    return obs, null


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--draws", type=int, default=2000)
    a = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    D, rng = load_bank070(a.data), np.random.default_rng(0)
    root, y, R = Path(a.out) / D.data_version, {d: D.y[D.day == d] for d in DAYS}, {}
    for c in sorted(x for x in root.iterdir() if x.is_dir() and not x.name.startswith("_")):
        have = {(r["seed"], r["val_day"]) for r in (json.loads(f.read_text("utf-8")) for f in c.glob("s*_d*.json"))}
        seeds = sorted({s for s, _ in have if all((s, d) in have for d in DAYS)})
        for d in DAYS if len(seeds) >= 3 else ():
            S = np.stack([pl.read_parquet(c / f"s{s}_d{d}.parquet")["score"].to_numpy() for s in seeds])
            o = np.stack([np.lexsort((rng.random(len(v)), -v)) for v in S])
            rk = np.empty_like(o)
            np.put_along_axis(rk, o, np.arange(1, o.shape[1] + 1)[None], 1)
            R[c.name, d] = rk
    names = sorted({n for n, _ in R})
    obs, null = test(R, y, a.draws, rng)
    mx = null.max(0)
    d = pl.DataFrame({"name": names, "ap": obs, "null_mean": null.mean(1), "null_q95": np.quantile(null, .95, 1),
                      "p": [(1 + (null[i] >= obs[i]).sum()) / (1 + a.draws) for i in range(len(names))],
                      "p_max": [(1 + (mx >= v).sum()) / (1 + a.draws) for v in obs]}).sort("p")
    d.write_csv(Path(a.out) / f"random_{D.bank}.csv")
    print(f"조건 {len(names)}개, 무작위 최댓값의 95% 지점 {np.quantile(mx, .95):.4f}")
    for r in d.iter_rows():
        print(r[0], *[round(v, 4) for v in r[1:]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
