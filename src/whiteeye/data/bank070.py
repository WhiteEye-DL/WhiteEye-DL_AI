"""070 은행 고정 시야(시나리오 A) 전처리 — 임시 검증용(공식 전처리 아님).

공통 명세 DATA_SPEC §9: 원본 은행 **문자열**로 먼저 거른 뒤(`from_bank == "070" or to_bank == "070"`),
거른 거래만으로 계좌 이력 · 관계 · 전날까지 스냅샷 특성을 다시 계산한다. 특성 계산 자체는 공통 코드
(`features.history`, `graph.snapshot`)를 그대로 쓴다.

기존 env_B_bank70(12/7)과 다른 점
  1. 은행 구분이 정수가 아니라 원본 문자열
  2. 환율 · 범주 사전 적합이 9/1~6 이 아니라 학습일 9/2~5(day 1~4)
  3. day 8 이후는 읽는 단계에서 버림(특성 · 파일 어디에도 없음)
  4. 상대 계좌가 타행이면 070 이 못 본 값을 0 이 아니라 null 로 두고 `*_full_view` · `*_snap_seen` 표시 열을 둠.
     `to_env_b_definition` 으로 0 채움 정의(env_B_bank70 과 같은 값)로 되돌릴 수 있다.

환율: 070 관여 거래에는 통화가 다른 거래가 0건이라 070 시야만으로는 환율을 구할 수 없다. 그래서 전체 은행의
학습일 9/2~5 교차통화 거래에서 통화별 상수 15개를 구해 '외부 환율표'처럼 쓴다. 거래 단위 타행 정보는 들어가지 않는다.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from ..bank_view import check_bank_id
from ..features.fx import add_usd_amounts, estimate_usd_rates
from ..features.history import (_tables, compute_account_features, compute_pair_features, transaction_features)
from ..graph.snapshot import SNAP_COLS, compute_snapshot_features
from .io import CANON_COLUMNS, SCHEMA, TS_FORMAT, check_header, load_accounts
from .prepare import CATS, FIT_DAYS

DAY0 = dt.datetime(2022, 9, 1)
LAST_DAY = 7                      # 9/8. Test 9/9~10(day 8~9)은 만들지 않는다
# PageRank 의 전체 노드 수. env_A · env_B 와 같은 정의를 쓰기 위한 고정 상수(원본 전체 계좌 수).
# 관측 계좌 수를 쓰면 미래에 등장할 계좌 수가 과거 특성에 섞이므로 상수로 둔다.
N_NODES_FIXED = 515_088

BASIC = ["log_amt_paid_usd", "log_amt_recv_usd", "amt_is_integer", "cross_currency", "same_bank", "self_tx", "hour",
         "weekday", "payment_format_code", "payment_currency_code", "receiving_currency_code",
         "src_entity_type", "dst_entity_type", "direction_wrt_bank"]
MASK = ["src_full_view", "dst_full_view", "src_snap_seen", "dst_snap_seen"]
CAT_COLS = ["payment_format_code", "payment_currency_code", "receiving_currency_code",
            "src_entity_type", "dst_entity_type", "direction_wrt_bank"]
META = ["tx_id", "day", "t", "from_bank", "to_bank"]


# ------------------------------------------------------------------ 읽기 · 적합
def scan_raw(csv_path: Path) -> pl.LazyFrame:
    """원본을 모두 문자열로 읽은 뒤 형을 바꾼다. 공통 `scan_trans` 는 polars 1.35(Colab)에서 schema 가 무시돼
    은행 ID 가 정수로 읽힌다(앞자리 0 이 사라짐). 2.2(로컬)에서는 두 방법의 결과가 같다."""
    check_header(csv_path)
    lf = pl.scan_csv(csv_path, has_header=False, skip_rows=1, new_columns=CANON_COLUMNS, infer_schema=False)
    return lf.with_row_index("tx_id").with_columns(
        pl.col("timestamp").str.strptime(pl.Datetime("ms"), TS_FORMAT),
        *[pl.col(c).cast(t) for c, t in SCHEMA.items() if t != pl.String])


def load_bank_raw(csv_path: Path, bank: str, last_day: int = LAST_DAY) -> pl.DataFrame:
    """원본 CSV 에서 은행 문자열로 거른 거래(day 0~last_day). tx_id = 원본 데이터 행 순번."""
    bank = check_bank_id(bank)
    end = DAY0 + dt.timedelta(days=last_day + 1)
    lf = (scan_raw(csv_path).filter((pl.col("from_bank") == bank) | (pl.col("to_bank") == bank)))
    return add_time(lf.collect(engine="streaming").filter(pl.col("timestamp") < end)).sort("tx_id")


def add_time(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns((pl.col("timestamp") - DAY0).dt.total_minutes().cast(pl.Int32).alias("t")).with_columns(
        (pl.col("t") // 1440).cast(pl.Int16).alias("day"), pl.col("tx_id").cast(pl.UInt32))


def fit_fx_all_banks(csv_path: Path, fit_days: tuple[int, int] = FIT_DAYS) -> pl.DataFrame:
    """전체 은행 · 학습일 교차통화 거래에서 통화별 USD 환산 상수(모듈 설명의 환율 항목)."""
    lo, hi = DAY0 + dt.timedelta(days=fit_days[0]), DAY0 + dt.timedelta(days=fit_days[1] + 1)
    cols = ["payment_currency", "receiving_currency", "amount_paid", "amount_received"]
    x = (scan_raw(csv_path).filter(pl.col("payment_currency") != pl.col("receiving_currency"))
         .select("timestamp", *cols).collect(engine="streaming"))
    return estimate_usd_rates(x.filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") < hi)).select(cols))


def fit_vocab(tx: pl.DataFrame, fit_days: tuple[int, int] = FIT_DAYS) -> dict[str, list[str]]:
    """범주 사전: 070 관여 거래 중 학습일에 나온 값만(정렬 순). 그 밖의 값은 -1(미지)."""
    f = tx.filter(pl.col("day").is_between(*fit_days))
    return {c: f[c].unique().sort().to_list() for c in CATS}


def own_entity_types(accounts_csv: Path, bank: str, nodes: pl.DataFrame) -> pl.DataFrame:
    """자기 계좌의 법인 유형만 돌려준다(타행 고객 정보는 은행이 모름). accounts.csv 의 은행 ID 는 앞자리 0 이 없다."""
    acc = load_accounts(accounts_csv).filter(pl.col("bank_id_raw") == str(int(bank))).select("account", "entity_type")
    return nodes.filter(pl.col("is_own") == 1).join(acc, on="account", how="left").select("node", "entity_type")


# ------------------------------------------------------------------ 특성
def build_nodes(tx: pl.DataFrame, bank: str) -> pl.DataFrame:
    """거른 거래에 나온 계좌만. 노드 번호는 (은행 문자열, 계좌) 정렬 순 — 번호 자체는 특성이 아니다."""
    n = pl.concat([tx.select(pl.col("from_bank").alias("bank"), pl.col("from_account").alias("account")),
                   tx.select(pl.col("to_bank").alias("bank"), pl.col("to_account").alias("account"))])
    return (n.unique().sort(["bank", "account"]).with_row_index("node")
            .with_columns(pl.col("node").cast(pl.Int32), (pl.col("bank") == bank).cast(pl.Int8).alias("is_own")))


def build_base(tx: pl.DataFrame, nodes: pl.DataFrame, rates: pl.DataFrame, vocab: dict) -> pl.DataFrame:
    m = nodes.select("node", "bank", "account")
    b = (tx.join(m.rename({"node": "src", "bank": "from_bank", "account": "from_account"}),
                 on=["from_bank", "from_account"], how="left", maintain_order="left")
         .join(m.rename({"node": "dst", "bank": "to_bank", "account": "to_account"}),
               on=["to_bank", "to_account"], how="left", maintain_order="left"))
    b = add_usd_amounts(b.lazy(), rates).collect()
    for c in CATS:
        b = b.with_columns(pl.col(c).replace_strict({v: i for i, v in enumerate(vocab[c])}, default=-1,
                                                    return_dtype=pl.Int16).alias(f"{c}_code"))
    # 공통 함수는 from_bank_id · to_bank_id 를 비교한다. 원본 문자열을 그대로 넘겨 012 = 0012 문제를 피한다
    return b.with_columns(pl.col("from_bank").alias("from_bank_id"), pl.col("to_bank").alias("to_bank_id")).sort("tx_id")


def build_features(base: pl.DataFrame, bank: str, own_types: pl.DataFrame | None = None,
                   type_vocab: list[str] | None = None, hide_unseen: bool = True) -> pl.DataFrame:
    """base(거른 거래만) → META + BASIC + 이력 + 관계 + MASK. 라벨 열은 쓰지도 내보내지도 않는다."""
    if base.filter((pl.col("from_bank") != bank) & (pl.col("to_bank") != bank)).height:
        raise ValueError(f"{bank} 이 관여하지 않은 거래가 입력에 있음")
    base = base.drop("is_laundering", strict=False).sort("tx_id")
    tf = transaction_features(base)
    h = base.select("tx_id", "t", "src", "dst", pl.col("amount_paid_usd").fill_null(0.0).alias("amt"))
    tabs = _tables(h)
    out = base.select(META).hstack(tf.drop("tx_id"))
    if own_types is not None:
        mp = {v: i for i, v in enumerate(type_vocab)}
        ty = own_types.with_columns(pl.col("entity_type").replace_strict(mp, default=-1, return_dtype=pl.Int16).alias("c"))
        for who in ("src", "dst"):
            v = base.select(pl.col(who).alias("node")).join(ty.select("node", "c"), on="node", how="left",
                                                           maintain_order="left")["c"].fill_null(-1)
            out = out.with_columns(v.cast(pl.Int16).alias(f"{who}_entity_type"))
    own_s, own_d = pl.col("from_bank") == bank, pl.col("to_bank") == bank
    out = out.with_columns(pl.when(own_s & own_d).then(0).when(own_s).then(1).otherwise(2).cast(pl.Int8)
                           .alias("direction_wrt_bank"))
    for who, role in (("src", "out"), ("dst", "in")):
        f = compute_account_features(h, who, tabs).with_columns(
            pl.when(pl.col(f"{who}_{role}_cnt") > 0)
            .then(tf["log_amt_paid_usd"] - (pl.col(f"{who}_{role}_amt_mean") + 1).log())
            .cast(pl.Float32).alias(f"amt_vs_{who}_{role}_mean_log"))
        out = out.hstack(f.drop("tx_id"))
    out = out.hstack(compute_pair_features(h).drop("tx_id"))
    n = max(N_NODES_FIXED, int(max(base["src"].max(), base["dst"].max())) + 1)
    snap = compute_snapshot_features(base.select("tx_id", "day", "src", "dst"), n).sort("tx_id")
    out = out.hstack(snap.drop("tx_id"))
    out = out.with_columns(
        own_s.cast(pl.Int8).alias("src_full_view"), own_d.cast(pl.Int8).alias("dst_full_view"),
        *[((pl.col(f"snap_{w}_in_deg") + pl.col(f"snap_{w}_out_deg")) > 0).cast(pl.Int8).alias(f"{w}_snap_seen")
          for w in ("src", "dst")])
    return _hide_unseen(out) if hide_unseen else out


def zero_means_unseen(cols) -> dict[str, list[str]]:
    """타행 계좌에서 0 이 '거래 없음'이 아니라 '070 이 본 것 없음'인 열(송신 · 수신 계좌별)."""
    out = {}
    for w in ("src", "dst"):
        hist = [c for c in cols if c.startswith(f"{w}_") and ("_cnt" in c or "_amt_sum" in c or "_amt_1440m" in c
                                                             or c.endswith("_uniq"))]
        out[w] = hist + [f"snap_{w}_{c}" for c in SNAP_COLS if f"snap_{w}_{c}" in cols]
    return out


def ratio_col(w: str) -> str:
    return f"{w}_{'out' if w == 'src' else 'in'}_activity_ratio_24h"


def _hide_unseen(f: pl.DataFrame) -> pl.DataFrame:
    """타행 계좌: 본 것이 없는 0 → null. 거래쌍(pair_*)은 양쪽 모두 070 관여라 전부 보이므로 0 을 그대로 둔다.
    상호 비율(snap_*_recip_ratio)은 그 계좌를 전날까지 본 적이 있으면 0 도 관측값이라 남긴다."""
    z = zero_means_unseen(f.columns)
    ex = []
    for w in ("src", "dst"):
        foreign = pl.col(f"{w}_full_view") == 0
        for c in z[w] + [ratio_col(w)]:
            unseen = (pl.col(f"{w}_snap_seen") == 0) if c.endswith("recip_ratio") else (pl.col(c) == 0)
            ex.append(pl.when(foreign & unseen).then(None).otherwise(pl.col(c)).alias(c))
    return f.with_columns(ex)


def to_env_b_definition(f: pl.DataFrame) -> pl.DataFrame:
    """null 로 숨긴 값을 기존 정의(0)로 되돌린다. 활동 비율은 누적 건수가 있을 때만 0, 없으면 원래도 null."""
    z = zero_means_unseen(f.columns)
    f = f.with_columns([pl.col(c).fill_null(0) for w in z for c in z[w]])
    return f.with_columns([pl.when(pl.col(ratio_col(w)).is_null()
                                   & (pl.col(f"{w}_{'out' if w == 'src' else 'in'}_cnt") > 0))
                           .then(0.0).otherwise(pl.col(ratio_col(w))).cast(pl.Float32).alias(ratio_col(w)) for w in z])


def feature_groups(cols: list[str]) -> dict[str, list[str]]:
    """basic / hist(이력만) / rel(관계만) / mask. 누적으로 합치면 common 의 basic · hist · relhist 묶음과 같다."""
    rel = [c for c in cols if c.startswith(("snap_", "pair_")) or c.endswith("_uniq")]
    used = set(META) | set(BASIC) | set(MASK) | set(rel)
    return {"basic": [c for c in BASIC if c in cols], "hist": [c for c in cols if c not in used], "rel": rel,
            "mask": [c for c in MASK if c in cols]}


def to_matrix(f: pl.DataFrame, cols: list[str]) -> np.ndarray:
    return f.select(pl.col(c).cast(pl.Float32) for c in cols).to_numpy()
