"""공통 기본 테이블(base) 생성: 노드 인덱스, 정수 시각, 일 인덱스, 시간순 분할, USD 추정 금액, 범주 코드."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

from ..features.fx import add_usd_amounts, estimate_usd_rates
from .io import account_key
from .split import find_day_split, last_full_day, split_labels

CATS = ["payment_format", "payment_currency", "receiving_currency"]


def build_base(trans_parquet: Path, accounts_parquet: Path, split_cfg: dict) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    lf = pl.scan_parquet(trans_parquet)
    keys_lf = lambda b, a: account_key(pl.col(b), pl.col(a))  # noqa: E731
    # 노드 인덱스: 계좌 키 정렬 순(결정적). accounts.csv 속성 결합
    keys = pl.concat([lf.select(keys_lf("from_bank_id", "from_account").alias("key")),
                      lf.select(keys_lf("to_bank_id", "to_account").alias("key"))]).unique().sort("key").collect()
    acc = pl.read_parquet(accounts_parquet).with_columns(keys_lf("bank_id", "account").alias("key"))
    nodes = keys.with_row_index("node").with_columns(pl.col("node").cast(pl.Int32))
    nodes = nodes.join(acc.select(["key", "bank_id", "bank_country", "entity_id", "entity_type"]), on="key",
                       how="left", maintain_order="left")
    del acc, keys
    m = nodes.select(["key", "node"]).lazy()
    t0 = lf.select(pl.col("timestamp").min()).collect().item()
    day0 = dt.datetime.combine(t0.date(), dt.time())
    # 메모리 절감: 필요한 컬럼만, 문자열 범주는 Categorical
    tx = (lf.with_columns(keys_lf("from_bank_id", "from_account").alias("src_key"),
                          keys_lf("to_bank_id", "to_account").alias("dst_key"))
          .join(m.rename({"key": "src_key", "node": "src"}), on="src_key", how="left")
          .join(m.rename({"key": "dst_key", "node": "dst"}), on="dst_key", how="left")
          .select("tx_id", "timestamp", "src", "dst", "from_bank_id", "to_bank_id",
                  "amount_paid", "amount_received",
                  *[pl.col(c).cast(pl.Categorical) for c in CATS], "is_laundering")
          .with_columns(((pl.col("timestamp") - pl.lit(day0)).dt.total_minutes()).cast(pl.Int32).alias("t"))
          .with_columns((pl.col("t") // 1440).cast(pl.Int16).alias("day"),
                        pl.col("from_bank_id").cast(pl.Int32), pl.col("to_bank_id").cast(pl.Int32))
          .sort("tx_id").collect(engine="streaming"))

    # 시간순 분할(꼬리 구간 분리)
    daily = tx.group_by("day").len().sort("day")
    counts = daily["len"].to_numpy()
    lfd = last_full_day(counts, split_cfg["min_daily_tx_for_full_day"]) if split_cfg.get("drop_tail_after_last_full_day") else len(counts) - 1
    i, j, err = find_day_split(counts[: lfd + 1], split_cfg["ratios"])
    tx = tx.with_columns(pl.Series("split", split_labels(tx["day"].to_numpy(), i, j, lfd)).cast(pl.Categorical))

    # 환율: train 구간만 사용
    rates = estimate_usd_rates(tx.filter(pl.col("split") == "train"))
    tx = add_usd_amounts(tx.lazy(), rates).collect()
    # 범주 코드: train 에서 본 값 기준 사전(미관측 값은 -1)
    meta_vocab = {}
    for c in CATS:
        vocab = tx.filter(pl.col("split") == "train")[c].cast(pl.String).unique().sort().to_list()
        mp = {v: i for i, v in enumerate(vocab)}
        tx = tx.with_columns(pl.col(c).cast(pl.String).replace_strict(mp, default=-1, return_dtype=pl.Int16)
                             .alias(f"{c}_code"))
        meta_vocab[c] = vocab

    meta = {
        "t0_day": str(day0), "n_tx": tx.height, "n_nodes": nodes.height,
        "daily_counts": counts.tolist(), "last_full_day": int(lfd),
        "split_days": {"train": [0, i - 1], "val": [i, j - 1], "test": [j, lfd], "tail": [lfd + 1, len(counts) - 1]},
        "split_max_rel_error": err,
        "split_stats": tx.group_by("split").agg(
            pl.len().alias("n"), pl.col("is_laundering").sum().alias("pos"),
            pl.col("timestamp").min().cast(pl.String).alias("start"),
            pl.col("timestamp").max().cast(pl.String).alias("end")).sort("start").to_dicts(),
        "fx_rates_train": rates.to_dicts(),
        "fx_missing_rows": int(tx["amount_paid_usd"].null_count()),
        "category_vocab": meta_vocab,
    }
    return tx, nodes, meta
