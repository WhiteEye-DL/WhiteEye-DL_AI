"""규칙 기반 기준 모델 / 1단계 경보 후보 생성기(기존 TMS 모사).

모든 임계값은 train 구간 분포(분위수)로만 정한다. 지급방식·통화 같은 합성 데이터 특유의
'지름길' 변수는 일부러 사용하지 않는다(일반적 거래모니터링 시나리오 모사: 고액, 단기 다수 송금/수취,
신규 계좌, 평소 대비 급증, 왕복 거래).
"""
from __future__ import annotations

import numpy as np
import polars as pl

RULES = {
    "high_amount": ("log_amt_paid_usd", 0.99),
    "fan_out_24h": ("src_out_cnt_1440m", 0.99),
    "fan_in_24h": ("dst_in_cnt_1440m", 0.99),
    "amount_spike_vs_src": ("amt_vs_src_out_mean_log", 0.99),
    "dst_activity_spike": ("dst_in_activity_ratio_24h", 0.99),
}

# 규칙 계산에 필요한 입력 컬럼(로더가 이 컬럼만 꺼내 쓰도록)
RULE_INPUTS = sorted({c for c, _ in RULES.values()} | {"src_is_new", "dst_is_new", "pair_rev_cnt", "log_amt_paid_usd"})


def fit_rules(train: pl.DataFrame) -> dict:
    th = {}
    for name, (col, q) in RULES.items():
        v = train[col].drop_nulls().drop_nans()
        th[name] = float(v.quantile(q)) if v.len() else np.inf
    return th


def rule_flags(df: pl.DataFrame, th: dict) -> pl.DataFrame:
    exprs = [(pl.col(col).fill_null(-np.inf) > th[name]).cast(pl.Int8).alias(f"rule_{name}")
             for name, (col, _) in RULES.items()]
    exprs.append(((pl.col("src_is_new") == 1) | (pl.col("dst_is_new") == 1)).cast(pl.Int8).alias("rule_new_account"))
    exprs.append((pl.col("pair_rev_cnt") > 0).cast(pl.Int8).alias("rule_round_trip"))
    return df.select(exprs)


def rule_score(df: pl.DataFrame, th: dict) -> np.ndarray:
    """발동 규칙 수 + 금액(동점 정렬용, 0~1 미만 가중)."""
    f = rule_flags(df, th)
    n = f.sum_horizontal().to_numpy().astype(float)
    amt = df["log_amt_paid_usd"].fill_null(0).to_numpy()
    return n + (amt - amt.min()) / (amt.max() - amt.min() + 1e-9) * 0.999
