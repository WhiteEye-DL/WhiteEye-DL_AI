"""데이터 내부 환율 추정.

외부 환율 자료가 없으므로, 송금통화≠수취통화인 교차통화 거래의
    amount_received / amount_paid  (수취통화 단위 / 지급통화 단위)
로부터 통화별 USD 가치를 최소제곱으로 추정한다. 누수 방지를 위해 train 구간 거래만 사용한다.

    log(ar) - log(ap) = v(pay) - v(recv),  v(USD) = 0
"""
from __future__ import annotations

import numpy as np
import polars as pl


def estimate_usd_rates(tx: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """반환: currency, usd_per_unit, n_pairs_obs, log_ratio_std_max (환율이 일정한지 점검용)."""
    lf = tx.lazy() if isinstance(tx, pl.DataFrame) else tx
    lf = lf.with_columns(pl.col("payment_currency").cast(pl.String), pl.col("receiving_currency").cast(pl.String))
    pairs = (
        lf.filter(pl.col("payment_currency") != pl.col("receiving_currency"))
        .filter((pl.col("amount_paid") > 0) & (pl.col("amount_received") > 0))
        .with_columns((pl.col("amount_received").log() - pl.col("amount_paid").log()).alias("lr"))
        .group_by(["payment_currency", "receiving_currency"])
        .agg(pl.col("lr").median().alias("lr_med"), pl.col("lr").std().alias("lr_std"), pl.len().alias("n"))
        .collect()
    )
    cur = sorted(set(pairs["payment_currency"]) | set(pairs["receiving_currency"]))
    if "US Dollar" not in cur:
        raise ValueError("USD 교차거래가 없어 기준통화를 정할 수 없음")
    idx = {c: i for i, c in enumerate(cur)}
    rows, b, w = [], [], []
    for p, r, lr, n in pairs.select(["payment_currency", "receiving_currency", "lr_med", "n"]).iter_rows():
        a = np.zeros(len(cur))
        a[idx[p]], a[idx[r]] = 1.0, -1.0
        rows.append(a)
        b.append(lr)
        w.append(np.sqrt(n))
    A, b, w = np.array(rows), np.array(b), np.array(w)
    # USD 고정: 제약식 추가
    anchor = np.zeros(len(cur))
    anchor[idx["US Dollar"]] = 1.0
    A = np.vstack([A * w[:, None], anchor * 1e3])
    b = np.concatenate([b * w, [0.0]])
    v, *_ = np.linalg.lstsq(A, b, rcond=None)
    nobs = {c: 0 for c in cur}
    for p, r, n in pairs.select(["payment_currency", "receiving_currency", "n"]).iter_rows():
        nobs[p] += n
        nobs[r] += n
    return pl.DataFrame({
        "currency": cur,
        "usd_per_unit": np.exp(v),
        "n_pairs_obs": [nobs[c] for c in cur],
    }).with_columns(pl.lit(float(pairs["lr_std"].fill_null(0).max())).alias("log_ratio_std_max"))


def add_usd_amounts(lf: pl.LazyFrame, rates: pl.DataFrame) -> pl.LazyFrame:
    r = rates.select(["currency", "usd_per_unit"]).lazy()
    return (
        lf.with_columns(pl.col("payment_currency").cast(pl.String).alias("_pc"),
                        pl.col("receiving_currency").cast(pl.String).alias("_rc"))
        .join(r.rename({"currency": "_pc", "usd_per_unit": "_pr"}), on="_pc", how="left")
        .join(r.rename({"currency": "_rc", "usd_per_unit": "_rr"}), on="_rc", how="left")
        .drop(["_pc", "_rc"])
        .with_columns(
            (pl.col("amount_paid") * pl.col("_pr")).cast(pl.Float32).alias("amount_paid_usd"),
            (pl.col("amount_received") * pl.col("_rr")).cast(pl.Float32).alias("amount_received_usd"),
        )
        .drop(["_pr", "_rr"])
    )
    return (
        lf.join(r.rename({"currency": "payment_currency", "usd_per_unit": "_pr"}), on="payment_currency", how="left")
        .join(r.rename({"currency": "receiving_currency", "usd_per_unit": "_rr"}), on="receiving_currency", how="left")
        .with_columns(
            (pl.col("amount_paid") * pl.col("_pr")).alias("amount_paid_usd"),
            (pl.col("amount_received") * pl.col("_rr")).alias("amount_received_usd"),
        )
        .drop(["_pr", "_rr"])
    )
