"""서비스 연동 파일 스키마 (제안 v0.1 — docs/01_planning/서비스연동_데이터계약_제안_v0.1.md 와 같은 열).

팀 합의 전이므로 열 이름은 바뀔 수 있다. 바뀌면 여기만 고친다.
평가 라벨(is_laundering · pattern · split · group)은 서비스 파일에 절대 넣지 않는다 → validate() 가 검사.
"""
from __future__ import annotations

import re

import numpy as np
import polars as pl

SCHEMAS = {
    "transactions": {"tx_id": pl.Int64, "event_time": pl.String, "day": pl.String, "from_bank_id": pl.Int64,
                     "from_account": pl.String, "from_account_id": pl.String, "to_bank_id": pl.Int64,
                     "to_account": pl.String, "to_account_id": pl.String, "amount_paid": pl.Float64,
                     "payment_currency": pl.String, "amount_received": pl.Float64, "receiving_currency": pl.String,
                     "amount_usd_est": pl.Float64, "payment_format": pl.String},
    "scores": {"tx_id": pl.Int64, "day": pl.String, "model_run_id": pl.String, "score_raw": pl.Float64,
               "score_prob": pl.Float64, "rank_in_day": pl.Int32, "risk_band": pl.String},
    "rule_hits": {"tx_id": pl.Int64, "day": pl.String, "rule_id": pl.String, "rule_version": pl.String,
                  "reason_text": pl.String},
    "related": {"anchor_tx_id": pl.Int64, "related_tx_id": pl.Int64, "rank": pl.Int32, "score": pl.Float64,
                "method": pl.String, "as_of_time": pl.String, "hop": pl.Int8, "direction": pl.String},
    "daily_queue": {"day": pl.String, "mode": pl.String, "k": pl.Int32, "tx_id": pl.Int64, "rank": pl.Int32,
                    "score_raw": pl.Float64, "rank_in_day": pl.Int32, "rule_hits": pl.List(pl.String),
                    "in_queue": pl.Boolean},
}
FORBIDDEN = re.compile(r"is_laundering|label|pattern|split|group|true_", re.I)
ACCOUNT_SEP = "_"   # 미정: 연구 코드는 ':' — 팀이 정하면 여기만 바꾼다


def account_id(bank, account) -> pl.Expr:
    return pl.concat_str([bank.cast(pl.String), pl.lit(ACCOUNT_SEP), account])


def rank_in_day(df: pl.DataFrame, score="score_raw") -> pl.Series:
    """그날 안에서 점수 내림차순, 동점 tx_id 오름차순 순위(1부터) — 평가기와 같은 규칙."""
    o = df.with_row_index("_i").sort(["day", score, "tx_id"], descending=[False, True, False])
    o = o.with_columns(pl.int_range(1, pl.len() + 1).over("day").cast(pl.Int32).alias("_r"))
    return o.sort("_i")["_r"]


def validate(name: str, df: pl.DataFrame) -> list[str]:
    """스키마 · 금지 열 · 기본 규칙 위반 목록(빈 목록 = 통과)."""
    errs = []
    want = SCHEMAS[name]
    for c, t in want.items():
        if c not in df.columns:
            errs.append(f"{name}: 열 없음 {c}")
        elif df.schema[c] != t:
            errs.append(f"{name}: {c} 타입 {df.schema[c]} ≠ {t}")
    extra = [c for c in df.columns if c not in want]
    if extra:
        errs.append(f"{name}: 정의되지 않은 열 {extra}")
    bad = [c for c in df.columns if FORBIDDEN.search(c)]
    if bad:
        errs.append(f"{name}: 평가 전용 열 포함 {bad}")
    if name == "scores" and not errs:
        if df["tx_id"].n_unique() != df.height:
            errs.append("scores: tx_id 중복")
        if not np.array_equal(rank_in_day(df).to_numpy(), df["rank_in_day"].to_numpy()):
            errs.append("scores: rank_in_day 가 점수 · tx_id 규칙과 다름")
    if name == "related" and not errs:
        if (df["anchor_tx_id"] == df["related_tx_id"]).any():
            errs.append("related: anchor 자신 포함")
    return errs
