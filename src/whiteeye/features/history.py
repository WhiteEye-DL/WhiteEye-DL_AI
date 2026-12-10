"""계좌의 과거 행동 특성 — '엄격히 이전(ts < t)' 거래만 사용하는 누수 방지 구현.

핵심 원리
---------
1) 이벤트 테이블(계좌, 시각, 값)을 (계좌, 시각) 단위로 묶어 계좌별 누적합을 만든다.
2) 각 거래(질의)는 polars join_asof(strategy='backward', allow_exact_matches=False)로
   '질의 시각보다 엄격히 이전'의 마지막 누적값을 가져온다.
   → 같은 분(minute)에 발생한 거래는 순서를 확정할 수 없으므로 서로의 특성에 포함되지 않는다(보수적 규칙).
3) 최근 w분 창 = cum(< t) - cum(< t - w) = 구간 [t-w, t) 의 이벤트.

입력 DataFrame 필수 컬럼: tx_id, t(정수, 분), src, dst(정수 노드 ID), amt(USD 추정 금액, null 허용)
"""
from __future__ import annotations

import numpy as np
import polars as pl

LOG = lambda c: (pl.col(c).fill_null(0) + 1).log()  # noqa: E731


def _cum_table(ev: pl.DataFrame) -> pl.DataFrame:
    """ev: k, t, a → (k, t) 단위 누적 (cn: 누적 건수, ca: 누적 금액, t_last: 해당 시각)."""
    g = (ev.group_by(["k", "t"]).agg(pl.len().alias("n"), pl.col("a").sum().alias("a"))
         .sort(["k", "t"])
         .with_columns(pl.col("n").cum_sum().over("k").alias("cn"),
                       pl.col("a").cum_sum().over("k").alias("ca"),
                       pl.col("t").alias("t_last")))
    return g.select(["k", "t", "cn", "ca", "t_last"]).sort("t")


def _prior(keys: np.ndarray | pl.Series, times: np.ndarray | pl.Series, table: pl.DataFrame,
           presorted: bool = False) -> pl.DataFrame:
    """각 (key, time) 질의에 대해 time 보다 '엄격히 이전' 누적값. 입력 순서대로 반환. 이력 없으면 0/null.

    presorted=True: times 가 이미 오름차순이면 정렬·역정렬을 생략(500만 건 기준 질의당 정렬 2회 절약)."""
    if presorted:
        q = pl.DataFrame({"k": keys, "t": times})
        r = q.join_asof(table, on="t", by="k", strategy="backward", allow_exact_matches=False, check_sortedness=False)
        return r.select(pl.col("cn").fill_null(0), pl.col("ca").fill_null(0.0), "t_last")
    q = pl.DataFrame({"_i": np.arange(len(keys)), "k": keys, "t": times}).sort("t")
    r = q.join_asof(table, on="t", by="k", strategy="backward", allow_exact_matches=False,
                    check_sortedness=False)
    return r.sort("_i").select(pl.col("cn").fill_null(0), pl.col("ca").fill_null(0.0), "t_last")


def _tables(tx: pl.DataFrame) -> dict:
    OUT = _cum_table(tx.select(pl.col("src").alias("k"), "t", pl.col("amt").alias("a")))
    IN = _cum_table(tx.select(pl.col("dst").alias("k"), "t", pl.col("amt").alias("a")))
    pairs = tx.group_by(["src", "dst"]).agg(pl.col("t").min())  # 거래상대별 최초 거래 시각
    UOUT = _cum_table(pairs.select(pl.col("src").alias("k"), "t", pl.lit(0.0).alias("a")))
    UIN = _cum_table(pairs.select(pl.col("dst").alias("k"), "t", pl.lit(0.0).alias("a")))
    return {"out": OUT, "in": IN, "uout": UOUT, "uin": UIN}


# 계좌 역할별 롤링 창: 송신계좌의 송금, 수신계좌의 수취는 모든 창 / 나머지는 24시간만
ROLL = {("src", "out"): (60, 1440, 10080), ("dst", "in"): (60, 1440, 10080),
        ("src", "in"): (1440,), ("dst", "out"): (1440,)}
F32 = pl.Float32


def compute_account_features(tx: pl.DataFrame, who: str, tables: dict | None = None) -> pl.DataFrame:
    """who ∈ {'src','dst'}: 해당 거래의 송신(수신) 계좌에 대한 엄격-이전 이력 특성."""
    tx = tx.select(["tx_id", "t", "src", "dst", pl.col("amt").fill_null(0.0)])
    tables = tables or _tables(tx)
    # 시각 순으로 한 번만 정렬해 두고 모든 asof 질의에서 정렬을 생략. 반환 직전에 tx_id 순으로 복원
    tx = tx.sort(["t", "tx_id"])
    t = tx["t"]; t_np = t.to_numpy(); key = tx[who]
    out = {"tx_id": tx["tx_id"]}
    for role in ("out", "in"):
        p = _prior(key, t, tables[role], presorted=True)
        out[f"{who}_{role}_cnt"] = p["cn"].cast(F32)
        out[f"{who}_{role}_amt_sum"] = p["ca"].cast(F32)
        out[f"{who}_{role}_amt_mean"] = (p["ca"] / p["cn"]).fill_nan(None).cast(F32)
        out[f"{who}_{role}_dt_last"] = (t - p["t_last"]).cast(F32)  # null = 이력 없음
        for w in ROLL[(who, role)]:
            pw = _prior(key, t_np - w, tables[role], presorted=True)
            out[f"{who}_{role}_cnt_{w}m"] = (p["cn"] - pw["cn"]).cast(F32)
            if w == 1440:
                out[f"{who}_{role}_amt_{w}m"] = (p["ca"] - pw["ca"]).cast(F32)
        del p
    out[f"{who}_out_uniq"] = _prior(key, t, tables["uout"], presorted=True)["cn"].cast(F32)
    out[f"{who}_in_uniq"] = _prior(key, t, tables["uin"], presorted=True)["cn"].cast(F32)
    f = pl.DataFrame(out).with_columns(
        (pl.col(f"{who}_out_cnt") + pl.col(f"{who}_in_cnt")).alias(f"{who}_any_cnt"),
        pl.min_horizontal(f"{who}_out_dt_last", f"{who}_in_dt_last").alias(f"{who}_dt_last_any"),
    ).with_columns((pl.col(f"{who}_any_cnt") == 0).cast(pl.Int8).alias(f"{who}_is_new"))
    # 최초 관측 이후 경과 시간: 최초 등장 시각 < t 인 경우만(그 외는 신규 → null)
    first = pl.concat([tx.select(pl.col("src").alias("k"), "t"), tx.select(pl.col("dst").alias("k"), "t")])         .group_by("k").agg(pl.col("t").min().alias("ft"))
    ft = tx.select(pl.col(who).alias("k"), "t").join(first, on="k", how="left", maintain_order="left")
    age = pl.Series((ft["t"] - ft["ft"])).cast(F32)
    f = f.with_columns(pl.when(pl.col(f"{who}_is_new") == 1).then(None).otherwise(age).alias(f"{who}_age"))
    role = "out" if who == "src" else "in"
    f = f.with_columns(
        (pl.col(f"{who}_{role}_cnt_1440m") / (pl.col(f"{who}_{role}_cnt") / (pl.col(f"{who}_age") / 1440).clip(lower_bound=1.0)))
        .fill_nan(None).cast(F32).alias(f"{who}_{role}_activity_ratio_24h"))
    return f.sort("tx_id")


def compute_pair_features(tx: pl.DataFrame) -> pl.DataFrame:
    """같은 (송신,수신) 쌍 및 역방향 쌍의 엄격-이전 반복 거래 특성(다중 엣지를 축약하지 않음)."""
    t = tx["t"]
    nmax = int(max(tx["src"].max(), tx["dst"].max())) + 1
    pk = tx["src"].cast(pl.Int64) * nmax + tx["dst"].cast(pl.Int64)
    rk = tx["dst"].cast(pl.Int64) * nmax + tx["src"].cast(pl.Int64)
    PAIR = _cum_table(pl.DataFrame({"k": pk, "t": t, "a": np.zeros(len(t))}))
    p = _prior(pk, t, PAIR)
    return pl.DataFrame({
        "tx_id": tx["tx_id"],
        "pair_cnt": p["cn"].cast(F32),
        "pair_dt_last": (t - p["t_last"]).cast(F32),
        "pair_rev_cnt": _prior(rk, t, PAIR)["cn"].cast(F32),
    })


def compute_history_features(tx: pl.DataFrame) -> pl.DataFrame:
    """소규모 데이터/테스트용: 모든 이력 특성을 한 번에 계산."""
    tx2 = tx.select(["tx_id", "t", "src", "dst", pl.col("amt").fill_null(0.0)])
    tabs = _tables(tx2)
    f = compute_account_features(tx2, "src", tabs)
    f = f.join(compute_account_features(tx2, "dst", tabs), on="tx_id", maintain_order="left")
    return f.join(compute_pair_features(tx2), on="tx_id", maintain_order="left")


def transaction_features(tx: pl.DataFrame) -> pl.DataFrame:
    """거래 자체 특성(해당 거래 시점에 이미 알려진 정보)."""
    return tx.select(
        "tx_id",
        LOG("amount_paid_usd").alias("log_amt_paid_usd"),
        LOG("amount_received_usd").alias("log_amt_recv_usd"),
        (pl.col("amount_paid") == pl.col("amount_paid").round(0)).cast(pl.Int8).alias("amt_is_integer"),
        (pl.col("payment_currency") != pl.col("receiving_currency")).cast(pl.Int8).alias("cross_currency"),
        (pl.col("from_bank_id") == pl.col("to_bank_id")).cast(pl.Int8).alias("same_bank"),
        (pl.col("src") == pl.col("dst")).cast(pl.Int8).alias("self_tx"),
        pl.col("timestamp").dt.hour().cast(pl.Int8).alias("hour"),
        pl.col("timestamp").dt.weekday().cast(pl.Int8).alias("weekday"),
        pl.col("payment_format_code"), pl.col("payment_currency_code"), pl.col("receiving_currency_code"),
    )


def add_ratio_features(f: pl.DataFrame, tf: pl.DataFrame) -> pl.DataFrame:
    """현재 거래금액 / 과거 평균 송금(수취) 금액."""
    g = f.join(tf.select(["tx_id", "log_amt_paid_usd"]), on="tx_id", how="left", maintain_order="left")
    return g.with_columns(
        pl.when(pl.col("src_out_cnt") > 0).then(pl.col("log_amt_paid_usd") - LOG("src_out_amt_mean"))
        .alias("amt_vs_src_out_mean_log"),
        pl.when(pl.col("dst_in_cnt") > 0).then(pl.col("log_amt_paid_usd") - LOG("dst_in_amt_mean"))
        .alias("amt_vs_dst_in_mean_log"),
    ).drop("log_amt_paid_usd")
