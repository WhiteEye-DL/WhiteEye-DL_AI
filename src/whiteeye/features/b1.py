"""B1(제한적 공유 통계) 검증용 구현 — 공식 구현은 이재혁 담당.

b1_recv_unique_senders_24h = 거래 시각 t 의 **수취 계좌**가 [t-1440분, t) 동안 전 은행 거래에서 받은 고유 송신 계좌 수.
같은 분 거래와 대상 거래 자신은 들어가지 않고, 라벨은 입력으로 받지 않는다.
"""
from __future__ import annotations

import polars as pl

COL = "b1_recv_unique_senders_24h"


def b1_unique_senders_24h(allx: pl.DataFrame, target: pl.DataFrame, window: int = 1440) -> pl.DataFrame:
    """allx(t, src, dst): 전 은행 거래. target(tx_id, t, dst): 값을 붙일 거래. 같은 (dst, t) 는 한 번만 계산한다."""
    q = target.select("dst", "t").unique()
    recv = allx.select("dst", pl.col("t").alias("s"), "src").join(q.select("dst").unique(), on="dst", how="semi")
    # 24시간 창 안 후보만 남기려고 (dst, 시각/창 길이) 칸으로 결합한 뒤 정확한 조건으로 거른다
    q2 = q.with_columns((pl.col("t") // window).alias("b"))
    r2 = recv.unique().with_columns((pl.col("s") // window).alias("b"))
    j = pl.concat([q2.join(r2.with_columns(pl.col("b") + k), on=["dst", "b"], how="inner") for k in (0, 1)])
    cnt = (j.filter((pl.col("s") < pl.col("t")) & (pl.col("s") >= pl.col("t") - window))
           .group_by("dst", "t").agg(pl.col("src").n_unique().cast(pl.Int32).alias(COL)))
    return (target.select("tx_id", "dst", "t").join(cnt, on=["dst", "t"], how="left", maintain_order="left")
            .select("tx_id", pl.col(COL).fill_null(0)))
