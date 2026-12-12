"""다른 사람이 만든 점수 파일(tx_id, score)을 같은 후보 · K 로 다시 채점한다. 입력 파일은 읽기만 한다.

  python scripts/bank070/score_external.py --data <070A 폴더> --scores scores_tx_id.parquet --name lightgbm_history_s42

표시: AP, 하루 상위 K 적중(공식 동점 규칙 = tx_id 오름차순)과 동점을 무작위로 골랐을 때의 기대 적중, 무작위 순위의 AP 범위.
점수의 tx_id 가 문자열이면 정수로 바꿔 맞춘다(바꾼 사실을 표시). 후보와 하나라도 다르면 evaluate_bank 가 멈춘다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_dl import KS, candidates  # noqa: E402  (src 경로도 여기서 잡힌다)
from whiteeye.bank_view import evaluate_bank, tie_report  # noqa: E402


def random_range(n: int, p: int, reps: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    i = np.arange(1, p + 1)
    v = [float(np.mean(i / np.sort(rng.choice(n, p, replace=False) + 1))) for _ in range(reps)]
    return float(np.mean(v)), *(float(q) for q in np.quantile(v, [0.025, 0.975]))


def rescore(cand: pl.DataFrame, scores: pl.DataFrame, *, bank: str, name: str, days=(6, 7)) -> pl.DataFrame:
    if "tx_id" not in scores.columns or "score" not in scores.columns:
        raise ValueError(f"tx_id, score 열이 필요함: {scores.columns}")
    s = scores.select("tx_id", "score")
    if not s["tx_id"].dtype.is_integer():
        print(f"tx_id 형식 {s['tx_id'].dtype} → 정수로 바꿔 대조")
    s = s.with_columns(pl.col("tx_id").cast(pl.Int64))
    ev = cand.filter(pl.col("day").is_in(list(days)))
    rows = pl.DataFrame(evaluate_bank(cand, s, bank=bank, scenario="A", model_id=name, run_id=name, ks=KS, eval_days=tuple(days)),
                        infer_schema_length=None)
    j = ev.join(s, on="tx_id")
    tie = pl.DataFrame([t for k in KS for t in tie_report(j["is_laundering"], j["score"], j["tx_id"], j["day"], k)])
    tie = tie.with_columns(pl.format("2022-09-0{}", pl.col("day") + 1).alias("day"))
    tot = tie.group_by("k").agg(pl.col("hits_random_tie", "n_tied_at_cut").sum()).with_columns(pl.lit("all").alias("day"))
    tie = pl.concat([tie.select("day", "k", "hits_random_tie", "n_tied_at_cut"), tot.select("day", "k", "hits_random_tie", "n_tied_at_cut")])
    out = rows.select("day", "k", "n_candidates", "n_positives", "n_reviewed", "n_tp", "ap").join(tie.with_columns(pl.col("k").cast(rows["k"].dtype)), on=["day", "k"], how="left")
    return out.sort("k", "day")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--csv", type=Path, help="결과 표를 저장할 새 파일")
    a = ap.parse_args(argv)
    if a.csv and a.csv.exists():
        raise SystemExit(f"이미 있는 파일은 덮어쓰지 않음: {a.csv}")
    bank = json.loads((a.data / "manifest.json").read_text("utf-8"))["bank_id"]
    cand = candidates(a.data, [6, 7])
    s = pl.read_parquet(a.scores)
    print(f"{a.scores.name} sha256 {hashlib.sha256(a.scores.read_bytes()).hexdigest()[:16]} · {s.height:,}행 · 열 {s.columns}")
    out = rescore(cand, s, bank=bank, name=a.name)
    lo = random_range(cand.height, int(cand["is_laundering"].sum()))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=6):
        print(out)
    print(f"점수 종류 {s['score'].n_unique():,}개 · 무작위 AP 평균 {lo[0]:.6f} (95% {lo[1]:.6f}~{lo[2]:.6f})")
    if a.csv:
        out.write_csv(a.csv)


if __name__ == "__main__":
    main()
