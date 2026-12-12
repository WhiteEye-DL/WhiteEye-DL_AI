"""학습 길이의 영향 — 저장된 학습 기록만 쓴다(다시 학습하지 않음).

  python scripts/bank070/curve_lab.py --out <L01_lab> --bank 012
조건마다 세 값을 비교한다(시드 평균, 세 검증일 평균).
- 끝: 정해 둔 횟수 끝의 AP
- 다른 날로 고름: 나머지 두 검증일의 시드 평균 곡선에서 가장 좋은 횟수를 골라 이 날에 적용(그 날의 라벨을 쓰지 않음)
- 최고: 그 날 그 시드의 최고값. 라벨을 보고 고른 값이라 부풀려져 있으며 참고로만 쓴다
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--bank", default="012")
    a = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    root = next(Path(a.out).glob(f"HI-Small-{a.bank}A-*"))
    rows = []
    for c in sorted(x for x in root.iterdir() if x.is_dir() and not x.name.startswith("_")):
        H = {}
        for f in c.glob("s*_d*.json"):
            r = json.loads(f.read_text("utf-8"))
            H[r["seed"], r["val_day"]] = {h["step"]: h["val_ap"] for h in r["history"]}
        days = sorted({d for _, d in H})
        seeds = sorted({s for s, _ in H if all((s, d) in H for d in days)})
        if len(days) < 3 or not seeds:
            continue
        steps = sorted(set.intersection(*[set(H[s, d]) for s in seeds for d in days]))
        A = np.array([[[H[s, d][k] for k in steps] for d in days] for s in seeds])        # [시드, 날, 횟수]
        m = A.mean(0)
        pick = [int(np.argmax(np.delete(m, i, 0).mean(0))) for i in range(len(days))]
        lofo = np.array([A[:, i, pick[i]] for i in range(len(days))])                      # [날, 시드]
        rows.append({"name": c.name, "seeds": len(seeds), "last": A[:, :, -1].mean(), "other_days": lofo.mean(), "best": A.max(2).mean(),
                     "steps": "/".join(str(steps[i]) for i in pick), "max_step": steps[-1],
                     **{f"d{d}": lofo[i].mean() for i, d in enumerate(days)}, "seed_min": lofo.mean(0).min(), "seed_max": lofo.mean(0).max()})
    d = pl.DataFrame(rows).sort("other_days", descending=True)
    d.write_csv(Path(a.out) / f"curves_{a.bank}.csv")
    for r in d.to_dicts():
        print(r["name"], r["seeds"], *[round(r[k], 3) for k in ("last", "other_days", "best")], r["steps"], r["max_step"],
              *[round(r[k], 3) for k in ("d3", "d4", "d5", "seed_min", "seed_max")])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
