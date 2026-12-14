"""E14b 원인 분리 요약 — 갱신 횟수 × 요일 처리(기존 학습 방식의 GINE, 주입 과제). 다시 학습하지 않고 저장된 결과만 읽는다.

  python scripts/bank070/split14_lab.py --out <L01_lab>
compare_lab.py 의 부트스트랩은 실제 라벨을 쓰므로 주입 과제에는 맞지 않는다. 여기서는 시드별 값만 쓴다.
판정(실행 전 고정, day1214/D_dl/PLAN.md): 바닥값 s1_mlp 보다 세 날 평균 AP 가 0.05 이상 높은 시드가 4개 이상이면 '찾음'.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

RUNS = {"s1_mlp": "이웃 없음(바닥값)", "q0_old": "기존: 800회 · 요일 포함", "q1_long": "학습량만: 3,000회", "q2_noweek": "요일만: 제외",
        "q3_both": "둘 다", "q4_new_week": "새 방식 · 요일 포함", "s1_gine": "새 방식 · 요일 제외"}
EFFECTS = {"학습량(요일 포함)": ("q1_long", "q0_old"), "학습량(요일 제외)": ("q3_both", "q2_noweek"), "요일 제외(800회)": ("q2_noweek", "q0_old"),
           "요일 제외(3,000회)": ("q3_both", "q1_long"), "요일 제외(새 방식)": ("s1_gine", "q4_new_week")}


def early_stop(hist, epochs=30):
    """기존 조기 종료를 저장된 곡선에 적용한 값: 검증 AP 가 epochs 에폭 동안 나아지지 않으면 멈추고 최고값을 쓴다. 반환 (AP, 멈춘 갱신)."""
    wait = epochs * 4                         # 9/6 은 하루 4개 = 에폭당 갱신 4번. 다른 날도 같은 갱신 수로 맞춘다
    best, at = -1.0, 0
    for h in hist:
        if h["val_ap"] > best:
            best, at = h["val_ap"], h["step"]
        elif h["step"] - at >= wait:
            return best, h["step"]
    return best, hist[-1]["step"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--bank", default="012")
    a = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    root = next(Path(a.out).glob(f"HI-Small-{a.bank}A-*"))
    R = {n: {(r["seed"], r["val_day"]): r for r in (json.loads(f.read_text("utf-8")) for f in (root / n).glob("s*_d*.json"))} for n in RUNS}
    ap = {n: {s: np.mean([v[s, d]["ap"] for d in (3, 4, 5)]) for s in sorted({s for s, _ in v}) if all((s, d) in v for d in (3, 4, 5))} for n, v in R.items()}
    out = {"runs": {}, "effects": {}}
    for n, t in RUNS.items():
        m = ap[n]
        if not m:
            print(f"{n:<12} {t}: 끝난 시드 없음")
            continue
        both = [s for s in m if s in ap["s1_mlp"]]
        hit = int(sum(m[s] - ap["s1_mlp"][s] >= .05 for s in both))
        r = {"seeds": len(m), "ap": float(np.mean(list(m.values()))), "per_seed": {k: round(float(x), 4) for k, x in m.items()}, "found_seeds": hit,
             "verdict": "미완" if len(both) < 5 else "찾음" if hit >= 4 else "못 찾음",
             "train_ap": float(np.mean([x["train_ap"] for x in R[n].values()]))}
        if n in ("q0_old", "q2_noweek"):
            e = {k: early_stop(x["history"]) for k, x in R[n].items()}
            r["early_stop_ap"] = float(np.mean([e[s, d][0] for s in m for d in (3, 4, 5)]))
            r["early_stop_ap_0906"] = [round(e[s, 5][0], 4) for s in m]
            r["early_stop_step_median"] = float(np.median([x[1] for x in e.values()]))
        out["runs"][n] = r
        print(f"{n:<12} {t}: 시드 {r['seeds']} AP {r['ap']:.4f} {list(r['per_seed'].values())} 찾은 시드 {hit} → {r['verdict']}, 학습 AP {r['train_ap']:.3f}"
              + (f" | 조기 종료 적용 AP {r['early_stop_ap']:.4f}, 멈춘 갱신 중앙 {r['early_stop_step_median']:.0f}, 9/6 {r['early_stop_ap_0906']}" if "early_stop_ap" in r else ""))
    for t, (x, b) in EFFECTS.items():
        s = [k for k in ap[x] if k in ap[b]]
        if s:
            d = np.array([ap[x][k] - ap[b][k] for k in s])
            v = "미완" if len(s) < 5 else "효과 있음" if abs(d.mean()) >= .05 and (np.sign(d) == np.sign(d.mean())).all() else "확인 안 됨"
            out["effects"][t] = {"seeds": len(s), "diff": float(d.mean()), "min": float(d.min()), "max": float(d.max()), "verdict": v}
            print(f"효과 {t}: {d.mean():+.4f} ({d.min():+.4f}~{d.max():+.4f}) 시드 {len(s)} {v}")
    (Path(a.out) / f"split14_{a.bank}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
