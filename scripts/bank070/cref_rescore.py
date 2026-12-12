"""C-ref: 기존 전체 시야 점수(common_v1)를 070 평가 후보로 다시 채점한다. 결과 status 는 항상 reference.

사용: PYTHONPATH=src python scripts/bank070/cref_rescore.py --csv <HI-Small_Trans.csv> --runs <.../common_v1>
      --manifest <derived/HI-Small/data_manifest.json> --eval-val <eval_val.parquet> --out <폴더> --table <csv>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye import bank_view as bv  # noqa: E402
from whiteeye.evaluate import selected_mask  # noqa: E402
from whiteeye.utils import sha256_file  # noqa: E402

KS = (50, 100, 200, 500, 1000)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    for x in ("csv", "runs", "manifest", "eval-val", "out", "table"):
        ap.add_argument(f"--{x}", type=Path, required=True)
    a = ap.parse_args()
    man = json.loads(a.manifest.read_text("utf-8"))
    raw_ok = sha256_file(a.csv) == man["raw_files"]["HI-Small_Trans.csv"]["sha256"]
    cand = bv.bank_candidates(bv.read_raw_bank_columns(a.csv), "070", (5, 6, 7))
    ev = cand.filter(pl.col("day") >= 6)
    old = pl.read_parquet(a.eval_val, columns=["tx_id", "day", "is_laundering"]).with_columns(pl.col("tx_id").cast(pl.Int64))
    j = ev.join(old, on="tx_id", how="left", suffix="_old")
    same = {"matched": int(j["day_old"].is_not_null().sum()), "n": ev.height,
            "label_diff": int((j["is_laundering"] != j["is_laundering_old"]).sum()), "day_diff": int((j["day"] != j["day_old"]).sum())}
    print("원본 해시 같음", raw_ok, "| tx_id · 라벨 · 날짜 대조", same, flush=True)
    full_day, full_tx = old["day"].to_numpy(), old["tx_id"].to_numpy()
    in070 = old["tx_id"].is_in(ev["tx_id"].implode()).to_numpy()
    yold = old["is_laundering"].to_numpy() == 1
    out, checks, mets = [], {}, []
    for d in sorted(p for p in a.runs.iterdir() if (p / "pred_val.parquet").exists()):
        cfg = json.loads((d / "config.json").read_text("utf-8"))
        sc = pl.read_parquet(d / "pred_val.parquet").with_columns(pl.col("tx_id").cast(pl.Int64))
        # 시점: env_A 특성은 거래 시각보다 엄격히 이전 거래(strict_prior) + 전날까지 스냅샷 → per_transaction_before_t
        cm = {"data_version": cfg["data_version"], "score_as_of": "per_transaction_before_t" if man["config_subset"]["features"]["strict_prior"] else None}
        c = bv.check_cref(cand, sc, cm, man["data_version"] if raw_ok else "raw-mismatch")
        checks[d.name] = {"usable": c.usable, "status": c.status, "reasons": c.reasons, "fit": cfg["split"].get("train_days")}
        if not c.usable:
            continue
        s070 = sc.filter(pl.col("tx_id").is_in(ev["tx_id"].implode()))
        m = bv.evaluate_bank(cand, s070, bank="070", scenario="C-ref", model_id=d.name, run_id=f"cref-{d.name}", status="reference", ks=KS)
        issues = bv.validate_results({"run_id": f"cref-{d.name}", "bank_id": "070", "scenario": "C-ref", "model_id": d.name.rsplit("_s", 1)[0],
                                      "data_version": cfg["data_version"], "split_version": "common_v1", "model_version": d.name,
                                      "feature_set": cfg["feature_set"], "seeds": [cfg["seed"]], "training_scope": "all_banks 9/2~5",
                                      "evaluation_scope": "bank 070 9/7~8", "candidate_count": ev.height, "status": "reference",
                                      "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, m)
        if issues:
            raise RuntimeError(issues)
        mets += m
        s = sc.join(old.select("tx_id"), on="tx_id", how="right", maintain_order="right")["score"].to_numpy()
        g = selected_mask(s, full_tx, full_day, 500, "daily")
        r = {(x["day"], x["k"]): x for x in m}
        al = r[("all", 500)]
        out.append({"model": d.name, "family": d.name.rsplit("_s", 1)[0], "seed": cfg["seed"], "n_candidates": al["n_candidates"],
                    "n_positives": al["n_positives"], "ap": al["ap"], "hits500": al["n_tp"], "recall500": al["recall_at_k"],
                    "precision500": al["precision_at_k"], **{f"hits{k}": r[("all", k)]["n_tp"] for k in KS if k != 500},
                    "hits500_0907": r[("2022-09-07", 500)]["n_tp"], "hits500_0908": r[("2022-09-08", 500)]["n_tp"],
                    "global_top500_rows_in_070": int((g & in070).sum()), "global_top500_pos_in_070": int((g & in070 & yold).sum()),
                    "ap_full_scope": json.loads((d / "metrics.json").read_text("utf-8"))["average_precision"], "status": "reference"})
        print(f"{d.name}: AP {al['ap']:.5f} hits@500 {al['n_tp']}/{al['n_positives']}", flush=True)
        del sc, s
    a.out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(out).write_csv(a.table)
    (a.out / "metrics.json").write_text(json.dumps(mets, ensure_ascii=False, indent=1), "utf-8")
    (a.out / "checks.json").write_text(json.dumps({"raw_sha256_match": raw_ok, "row_check": same, "runs": checks,
        "condition_differences": [
            "학습 거래: 전 은행 9/2~5(common_v1 은 음성 전체) — A 는 070 관여 거래만",
            "특성: 전 은행 거래로 계산한 이력 · 관계(env_A). 070 이 볼 수 없는 정보가 들어 있다",
            "환율 · 범주 사전 적합: 기존 공통 가공은 9/1~6(split=train) — 현재 규칙은 9/2~5",
            "정규화 통계(MLP · ResMLP): common_v1 학습 날짜 9/2~5 전체 행이라 현재 규칙과 같음",
            "은행 ID: 기존 same_bank 는 정수 비교(070 은 영향 없음, 전체 77건)",
            "조기 종료: 저장소 LightGBM 은 AP 와 logloss 중 먼저 멈춘 지표 기준"]}, ensure_ascii=False, indent=1), "utf-8")
    print("확인 실패:", {k: v["reasons"] for k, v in checks.items() if not v["usable"]})


if __name__ == "__main__":
    main()
