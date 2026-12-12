"""run_dl.py 점수 채점(학습과 분리). 평가 코드는 whiteeye.bank_view.evaluate_bank 를 그대로 쓴다.

  python scripts/bank070/eval_dl.py --data <wk1212_070A 폴더> --runs <out>/<data_version>              # 9/6 만(선택용)
  python scripts/bank070/eval_dl.py --data ... --runs ... --final "고른 설정과 이유"                    # 9/7~8 (설정 고정 뒤 1회)

결과: <runs>/eval_inner.csv 또는 eval_final.csv(실행 · 시드 · 날짜별 한 줄)와 *_summary.csv(시드 평균 · 표준편차).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.bank_view import evaluate_bank  # noqa: E402
from whiteeye.utils import save_json  # noqa: E402


def candidates(data: Path, days) -> pl.DataFrame:
    k = pl.col("tx_id").cast(pl.Int64)
    e = pl.scan_parquet(data / "edges.parquet").select(k, pl.col("day").cast(pl.Int32)).filter(pl.col("day").is_in(days))
    return e.join(pl.scan_parquet(data / "labels.parquet").select(k, "is_laundering"), on="tx_id", how="left").sort("tx_id").collect()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True, help="<out>/<data_version>")
    ap.add_argument("--ks", type=int, nargs="*", default=[500])
    ap.add_argument("--final", metavar="사유", help="평가일(9/7~8) 채점. 선택을 마친 설정을 적는다(파일에 기록)")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    man = json.loads((a.data / "manifest.json").read_text("utf-8"))
    ver = man["data_version"]
    if a.runs.name != ver:
        raise SystemExit(f"data_version 다름: {a.runs.name} ≠ {ver}")
    days, tag = ([6, 7], "final") if a.final else ([5], "inner")
    cand = candidates(a.data, days)
    rows = []
    for f in sorted(a.runs.glob("*/*/DONE")):
        rd = f.parent
        if a.final and "__inject" in rd.name:       # 신호 주입은 day 1~5 에만 넣었으므로 평가일 채점 대상이 아님
            continue
        name, seed = rd.name.rsplit("_s", 1)
        s = pl.read_parquet(rd / "scores.parquet").join(cand.select("tx_id"), on="tx_id", how="semi")
        uniq = {d: g["score"].n_unique() for (d,), g in s.join(cand.select("tx_id", "day"), on="tx_id").group_by("day")}
        rows += [{"stage": rd.parent.name, "seed": int(seed), "min_daily_unique_scores": min(uniq.values()), **r}
                 for r in evaluate_bank(cand, s, bank=man["bank_id"], scenario="A", model_id=name, run_id=rd.name, ks=tuple(a.ks), eval_days=tuple(days))]
    if not rows:
        raise SystemExit("끝난 실행이 없음")
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_csv(a.runs / f"eval_{tag}.csv")
    m = ["ap", "recall_at_k", "precision_at_k", "n_tp"]
    sm = (df.group_by(["stage", "model_id", "day", "k"], maintain_order=True)
          .agg(pl.len().alias("n_seeds"), pl.col("n_positives").first(), pl.col("n_candidates").first(),
               *[pl.col(c).mean().alias(f"{c}_mean") for c in m], *[pl.col(c).std().alias(f"{c}_sd") for c in m]))
    sm.write_csv(a.runs / f"eval_{tag}_summary.csv")
    if a.final:
        save_json({"reason": a.final, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_runs": df["run_id"].n_unique()}, a.runs / "eval_final_note.json")
    with pl.Config(tbl_rows=200, tbl_cols=20, tbl_width_chars=180, fmt_str_lengths=40):
        print(sm.filter(pl.col("day") == "all").select("stage", "model_id", "k", "n_seeds", "ap_mean", "ap_sd", "recall_at_k_mean", "n_tp_mean", "n_positives"))


if __name__ == "__main__":
    main()
