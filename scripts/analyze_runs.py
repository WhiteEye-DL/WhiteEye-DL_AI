"""여러 실험의 Val 예측을 같은 평가기로 묶어 비교 · 실패 분석. (모델 선택용 아님 — 비교 · 원인 파악용)

출력: outputs/runs/<data_version>/analysis.md · analysis.json
  1) 요약표 2) 모델 간 미탐 중복(K 기본값, 일별) 3) 패턴 유형별 재현율 4) 그룹 크기별 발견율
  5) 지급방식별 FN 6) 모두가 놓친 양성의 특징(패턴 유형 · 그룹 여부)
사용: python scripts/analyze_runs.py [실험명 ...]   (생략 시 결과가 있는 모든 실험)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from whiteeye.evaluate import UNGROUPED, EvalConfig, miss_overlap, selected_mask  # noqa: E402
from whiteeye.utils import load_config, root_dir, save_json, work_dir  # noqa: E402


def f(v, nd=3):
    return "-" if v is None else f"{v:.{nd}f}"


def main():
    dcfg = load_config("data")
    ecfg = EvalConfig.from_yaml(load_config("eval"))
    man = json.loads((work_dir(dcfg) / "data_manifest.json").read_text("utf-8"))
    root = root_dir("outputs", dcfg) / "runs" / man["data_version"]
    names = sys.argv[1:] or sorted(p.parent.name for p in root.glob("*/metrics.json"))
    ev = pl.read_parquet(work_dir(dcfg) / "eval_val.parquet")
    scores, mets = {}, {}
    for n in names:
        p = pl.read_parquet(root / n / "pred_val.parquet")
        assert np.array_equal(p["tx_id"].to_numpy(), ev["tx_id"].to_numpy())
        scores[n] = p["score"].to_numpy()
        mets[n] = json.loads((root / n / "metrics.json").read_text("utf-8"))
    k = ecfg.k_default
    ks = str(k)
    L = [f"# 기준 모델 비교 · 실패 분석 (Val, {man['data_version']})", "",
         "> AI 작성 초안. 튜닝하지 않은 기본 설정 · CPU 실행 결과. 1~6절은 실험당 seed 1개(7절에 시드 반복). 모델 선택 근거로 쓰지 않는다.", "",
         f"## 1. 요약 (K={k}/일, 거래 단위)", "",
         "| 실험 | AP | R@100/일 | R@500/일 | P@500/일 | R@1000/일 | F1(Val최적) | 그룹발견 | 처음보는그룹 | 그룹없는양성R | 하루K(R=0.5) | 학습초 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, m in mets.items():
        g = m.get("groups", {})
        L.append(f"| {n} | {f(m['average_precision'], 4)} | {f(m['at_k']['100']['daily']['recall'])} | "
                 f"{f(m['at_k'][ks]['daily']['recall'])} | {f(m['at_k'][ks]['daily']['precision'])} | "
                 f"{f(m['at_k']['1000']['daily']['recall'])} | {f(m['f1']['f1'])} | {f(g.get('group_discovery_rate'))} | "
                 f"{f(g.get('first_seen_groups', {}).get('rate'))} | {f(g.get('ungrouped_positives', {}).get('recall'))} | "
                 f"{m['reviews_for_recall']['daily_k_needed'].get('0.5')} | {m['timing'].get('train_sec')} |")
    mo = miss_overlap(ev, scores, k, "daily")
    L += ["", f"## 2. 미탐 중복 (일별 K={k}, Val 양성 {mo['pos']}건)", "",
          f"- 모든 모델이 놓친 양성: **{mo['missed_by_all']}건** ({mo['missed_by_all'] / mo['pos']:.1%})", "",
          "| A | B | 둘 다 놓침 | A만 놓침 | B만 놓침 | Jaccard |", "|---|---|---:|---:|---:|---:|"]
    key_pairs = [r for r in mo["pairwise"] if not ("_wbce" in r["a"] + r["b"] or "_focal" in r["a"] + r["b"]
                                                   or "_posx" in r["a"] + r["b"] or "_label" in r["a"] + r["b"]
                                                   or "groupw" in r["a"] + r["b"])]
    for r in key_pairs:
        L.append(f"| {r['a']} | {r['b']} | {r['both_missed']} | {r['only_a_missed']} | {r['only_b_missed']} | {f(r['jaccard'])} |")
    # 3. 패턴 유형별 재현율
    types = sorted({d["pattern_type"] for m in mets.values() for d in m["groups"]["recall_by_pattern_type"]})
    L += ["", f"## 3. 패턴 유형별 재현율 (일별 K={k})", "", "| 실험 | " + " | ".join(types) + " |",
          "|---|" + "---:|" * len(types)]
    for n, m in mets.items():
        d = {r["pattern_type"]: r for r in m["groups"]["recall_by_pattern_type"]}
        L.append(f"| {n} | " + " | ".join(f(d[t]["recall"]) if t in d else "-" for t in types) + " |")
    pos_by_type = {r["pattern_type"]: r["pos"] for r in next(iter(mets.values()))["groups"]["recall_by_pattern_type"]}
    L.append("| (양성 수) | " + " | ".join(str(pos_by_type.get(t, "-")) for t in types) + " |")
    # 4. 그룹 크기별 발견율
    bins = sorted({d["size_bin"] for m in mets.values() for d in m["groups"]["discovery_by_size_bin"]})
    L += ["", "## 4. 그룹 크기별 발견율", "", "| 실험 | " + " | ".join(bins) + " |", "|---|" + "---:|" * len(bins)]
    for n, m in mets.items():
        d = {r["size_bin"]: r for r in m["groups"]["discovery_by_size_bin"]}
        L.append(f"| {n} | " + " | ".join(f"{f(d[b]['rate'])} ({d[b]['found']}/{d[b]['groups']})" if b in d else "-"
                                         for b in bins) + " |")
    # 5. 지급방식별 FN
    L += ["", "## 5. 지급방식별 놓친 양성(FN) · 오경보(FP)", ""]
    pf = sorted({r["v"] for m in mets.values() for r in m["fp_fn_breakdown"].get("payment_format", [])})
    L += ["| 실험 | " + " | ".join(f"{p} FN/양성 · FP" for p in pf) + " |", "|---|" + "---:|" * len(pf)]
    for n, m in mets.items():
        d = {r["v"]: r for r in m["fp_fn_breakdown"].get("payment_format", [])}
        L.append(f"| {n} | " + " | ".join(f"{d[p]['fn']}/{d[p]['pos']} · {d[p]['fp']}" if p in d else "-" for p in pf) + " |")
    # 6. 모두 놓친 양성의 구성
    y = ev["is_laundering"].to_numpy().astype(bool)
    tie, day = ev["tx_id"].to_numpy(), ev["day"].to_numpy()
    allmiss = y.copy()
    for s in scores.values():
        allmiss &= ~selected_mask(s, tie, day, k, "daily")
    am = ev.filter(pl.Series(allmiss)).with_columns(pl.col("pattern_type").fill_null(UNGROUPED))
    comp = am.group_by("pattern_type").len().sort("len", descending=True).to_dicts()
    pfm = am.group_by("payment_format").len().sort("len", descending=True).to_dicts()
    L += ["", f"## 6. 모든 모델이 놓친 양성 {am.height}건의 구성", "",
          "- 패턴 유형: " + ", ".join(f"{r['pattern_type']} {r['len']}" for r in comp),
          "- 지급방식: " + ", ".join(f"{r['payment_format']} {r['len']}" for r in pfm)]
    # 7. 시드 반복 (summary.csv 의 같은 설정을 seed 별로 묶음: 이름 끝 _s<seed> 제거, 접미사 없는 실험 = seed 42)
    sm = pl.read_csv(root / "summary.csv").with_columns(pl.col("experiment").str.replace(r"_s\d+$", "").alias("cfg"))
    agg = (sm.group_by("cfg").agg(pl.len().alias("n"), pl.col("seed").sort().alias("seeds"),
                                  pl.col("AP").mean().alias("ap_m"), pl.col("AP").min().alias("ap_lo"),
                                  pl.col("AP").max().alias("ap_hi"), pl.col(f"R@{k}_daily").mean().alias("r_m"),
                                  pl.col(f"R@{k}_daily").min().alias("r_lo"), pl.col(f"R@{k}_daily").max().alias("r_hi"),
                                  pl.col("group_discovery").mean().alias("g_m"))
           .filter(pl.col("n") > 1).sort("cfg"))
    if agg.height:
        L += ["", "## 7. 시드 반복 (모델 시드만 변경, 데이터 표본 고정)", "",
              f"| 설정 | 시드 | AP 평균 (최소~최대) | R@{k}/일 평균 (최소~최대) | 그룹발견 평균 |", "|---|---|---:|---:|---:|"]
        for r in agg.iter_rows(named=True):
            L.append(f"| {r['cfg']} | {','.join(map(str, r['seeds']))} | {f(r['ap_m'])} ({f(r['ap_lo'])}~{f(r['ap_hi'])}) | "
                     f"{f(r['r_m'])} ({f(r['r_lo'])}~{f(r['r_hi'])}) | {f(r['g_m'])} |")
    (root / "analysis.md").write_text("\n".join(L) + "\n", "utf-8")
    save_json({"miss_overlap": mo, "all_missed_composition": {"pattern_type": comp, "payment_format": pfm}},
              root / "analysis.json")
    print("\n".join(L))


if __name__ == "__main__":
    main()
