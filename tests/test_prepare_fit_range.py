"""build_base 변환 적합 범위 회귀 테스트 (합성 소규모 데이터).

공통 분할 common_v1(D-B1): 9/1 이력 전용, 9/2~5 학습, 9/6 내부 검증, 9/7~8 Val.
환율 · 범주 사전은 학습 거래(day 1~4 = 9/2~5)에서만 구해야 하므로,
9/1(day 0)과 9/6 이후(day >= 5) 거래를 바꿔도 meta 의 환율 · 사전은 그대로여야 한다.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from whiteeye.data.prepare import build_base
from whiteeye.features.leakage import train_only_statistics

N_DAYS, PER_DAY = 10, 40
SPLIT_CFG = {"ratios": [0.6, 0.2, 0.2], "drop_tail_after_last_full_day": True, "min_daily_tx_for_full_day": 1}
CURS = ["US Dollar", "Euro", "Yen"]
USD_PER = {"US Dollar": 1.0, "Euro": 1.1, "Yen": 0.007}


def _synth(tmp_path, name: str, mutate=None):
    rng = np.random.default_rng(0)
    n = N_DAYS * PER_DAY
    day = np.repeat(np.arange(N_DAYS), PER_DAY)
    minute = rng.integers(0, 1440, n)
    t0 = dt.datetime(2022, 9, 1)
    ts = [t0 + dt.timedelta(days=int(d), minutes=int(m)) for d, m in zip(day, minute)]
    pc = rng.choice(CURS, n)
    rc = rng.choice(CURS, n)
    paid = rng.uniform(10, 1000, n)
    recv = paid * np.array([USD_PER[a] / USD_PER[b] for a, b in zip(pc, rc)])
    tx = pl.DataFrame({
        "tx_id": np.arange(n), "timestamp": ts,
        "from_bank_id": rng.integers(1, 4, n), "from_account": [f"A{i}" for i in rng.integers(0, 30, n)],
        "to_bank_id": rng.integers(1, 4, n), "to_account": [f"A{i}" for i in rng.integers(0, 30, n)],
        "amount_paid": paid, "amount_received": recv,
        "payment_currency": pc, "receiving_currency": rc,
        "payment_format": rng.choice(["ACH", "Cheque", "Wire"], n),
        "is_laundering": (rng.random(n) < 0.05).astype(np.int8),
        "_day": day,
    })
    if mutate is not None:
        tx = mutate(tx)
    tp, ap = tmp_path / f"{name}_trans.parquet", tmp_path / f"{name}_acc.parquet"
    tx.drop("_day").write_parquet(tp)
    keys = tx.select(pl.col("from_bank_id").alias("bank_id"), pl.col("from_account").alias("account")).vstack(
        tx.select(pl.col("to_bank_id").alias("bank_id"), pl.col("to_account").alias("account"))).unique()
    keys.with_columns(pl.lit("US").alias("bank_country"), pl.lit("E").alias("entity_id"),
                      pl.lit("Corporation").alias("entity_type")).write_parquet(ap)
    return build_base(tp, ap, SPLIT_CFG)


def _outside_fit_range(tx: pl.DataFrame) -> pl.DataFrame:
    """9/1(day 0)과 9/6 이후(day >= 5) 거래만 바꾼다: 금액 비율 왜곡 + 새 범주 값."""
    out = (pl.col("_day") == 0) | (pl.col("_day") >= 5)
    return tx.with_columns(
        pl.when(out).then(pl.col("amount_received") * 37.0).otherwise(pl.col("amount_received")).alias("amount_received"),
        pl.when(out).then(pl.lit("Reinvestment")).otherwise(pl.col("payment_format")).alias("payment_format"),
        pl.when(out & (pl.col("_day") == 5)).then(pl.lit("Bitcoin")).otherwise(pl.col("receiving_currency"))
        .alias("receiving_currency"),
    )


def test_split_is_common_v1_shape(tmp_path):
    """전제 확인: 합성 데이터에서 옛 split=train 은 day 0~5(9/1~6)로, 적합 범위(day 1~4)보다 넓다."""
    _, _, meta = _synth(tmp_path, "a")
    assert meta["split_days"]["train"] == [0, 5]


def test_fit_stats_ignore_rows_outside_train_days(tmp_path):
    _, _, m1 = _synth(tmp_path, "a")
    _, _, m2 = _synth(tmp_path, "b", _outside_fit_range)
    r1 = {d["currency"]: d["usd_per_unit"] for d in m1["fx_rates_train"]}
    r2 = {d["currency"]: d["usd_per_unit"] for d in m2["fx_rates_train"]}
    assert r1.keys() == r2.keys()
    assert np.allclose([r1[c] for c in r1], [r2[c] for c in r1], rtol=1e-9)
    assert m1["category_vocab"] == m2["category_vocab"]
    assert "Reinvestment" not in m2["category_vocab"]["payment_format"]


def test_unseen_category_outside_fit_range_is_unknown_code(tmp_path):
    base, _, meta = _synth(tmp_path, "b", _outside_fit_range)
    reinv = base.filter(pl.col("payment_format").cast(pl.String) == "Reinvestment")
    assert reinv.height > 0 and (reinv["payment_format_code"] == -1).all()


def test_leakage_check_uses_fit_days(tmp_path):
    """누수 점검은 split 이 아니라 적합 날짜로 다시 구해 meta 와 비교해야 한다."""
    base, _, meta = _synth(tmp_path, "b", _outside_fit_range)
    assert train_only_statistics(base.lazy(), meta)["ok"]
    # 옛 방식(split=train, 9/1~6)으로 만든 meta 는 잡아내야 한다
    old_vocab = {c: sorted(base.filter(pl.col("split") == "train")[c].cast(pl.String).unique().to_list())
                 for c in meta["category_vocab"]}
    legacy = {k: v for k, v in meta.items() if k != "fit_days"} | {"category_vocab": old_vocab}
    assert not train_only_statistics(base.lazy(), legacy)["ok"]
