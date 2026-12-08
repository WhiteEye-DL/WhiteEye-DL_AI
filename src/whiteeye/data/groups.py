"""패턴 그룹(사건) 표 — 평가 · 손실 가중 전용. 특성으로 쓰면 누수다.

group_id      = Patterns.txt 의 LAUNDERING ATTEMPT 블록 번호(pattern_id)
group_size    = 패턴 파일에 적힌 그룹 거래 수(데이터와 매칭되지 않은 행 포함, 구간을 가리지 않은 전체 크기)
first_seen_group = 이 그룹의 거래가 Train 구간에 한 건도 없음 (모델이 학습 중 본 적 없는 사건)
그룹 없는 양성: 패턴 파일에 없는 양성 거래(HI-Small 약 38%) → group_id = null, 평가에서 UNGROUPED 로 따로 센다.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from .patterns import parse_patterns


def build_group_tables(base: pl.DataFrame | pl.LazyFrame, pattern_tx: pl.DataFrame,
                       patterns_txt: Path | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """반환 (groups, tx_groups)
    groups    : group_id, pattern_type, pattern_detail, group_size, n_matched, first_t, last_t, first_day, last_day,
                n_train, n_val, n_test, n_tail, first_split, first_seen_group
    tx_groups : tx_id, group_id, pattern_type, group_size, first_seen_group   (패턴에 속한 거래만)
    """
    lf = base.lazy() if isinstance(base, pl.DataFrame) else base
    pt = pattern_tx.select(pl.col("tx_id").cast(pl.UInt32), pl.col("pattern_id").cast(pl.Int64).alias("group_id"),
                           "pattern_type").drop_nulls("tx_id")
    if pt["tx_id"].n_unique() != pt.height:
        raise ValueError("한 거래가 여러 그룹에 매칭됨 — 그룹 규칙 재검토 필요")
    tx = (lf.select("tx_id", "t", "day", pl.col("split").cast(pl.String))
          .join(pt.lazy(), on="tx_id", how="inner").collect())
    g = (tx.group_by("group_id").agg(
        pl.col("pattern_type").first(), pl.len().alias("n_matched"),
        pl.col("t").min().alias("first_t"), pl.col("t").max().alias("last_t"),
        pl.col("day").min().alias("first_day"), pl.col("day").max().alias("last_day"),
        *[(pl.col("split") == s).sum().alias(f"n_{s}") for s in ("train", "val", "test", "tail")],
        pl.col("split").sort_by("t").first().alias("first_split")))
    if patterns_txt is not None and Path(patterns_txt).exists():
        att, _ = parse_patterns(Path(patterns_txt))
        g = g.join(att.select(pl.col("pattern_id").cast(pl.Int64).alias("group_id"), "pattern_detail",
                              pl.col("n_rows").cast(pl.Int64).alias("group_size")), on="group_id", how="left")
    else:
        g = g.with_columns(pl.lit(None, pl.String).alias("pattern_detail"), pl.col("n_matched").cast(pl.Int64).alias("group_size"))
    g = g.with_columns((pl.col("n_train") == 0).alias("first_seen_group")).sort("group_id")
    txg = pt.join(g.select("group_id", "group_size", "first_seen_group"), on="group_id", how="left").sort("tx_id")
    return g, txg


def eval_frame(labels: pl.LazyFrame, tx_groups: pl.DataFrame, base: pl.LazyFrame, splits=("val",)) -> pl.DataFrame:
    """평가기 입력 프레임: labels + 그룹 + FP/FN 분해용 거래 속성(평가 전용)."""
    attrs = base.select("tx_id", pl.col("payment_format").cast(pl.String),
                        (pl.col("payment_currency").cast(pl.String) != pl.col("receiving_currency").cast(pl.String))
                        .cast(pl.Int8).alias("cross_currency"),
                        (pl.col("from_bank_id") == pl.col("to_bank_id")).cast(pl.Int8).alias("same_bank"))
    return (labels.filter(pl.col("split").cast(pl.String).is_in(list(splits)))
            .join(attrs, on="tx_id", how="left")
            .join(tx_groups.lazy(), on="tx_id", how="left")
            .sort("tx_id").collect())
