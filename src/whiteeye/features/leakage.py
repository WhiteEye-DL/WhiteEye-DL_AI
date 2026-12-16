"""누수 자동 점검 — 저장된 특성 파일이 다음 4가지를 지키는지 실제 데이터로 확인한다.

1) 미래 정보   : cut_day 이후 거래를 지우고 다시 계산해도 cut 이전 거래의 특성이 같다
2) 같은 시각   : 표본 거래마다 '엄격히 이전(t' < t)' 거래만 직접 세어 저장값과 비교. 같은 분 거래 수도 보고
3) 라벨        : 특성 컬럼 이름에 라벨 · 그룹 · 분할 정보가 없다 (+ 합성 테스트: 라벨을 섞어도 특성 불변)
4) 전체 기간 통계: 환율 · 범주 사전은 Train 만으로 다시 구한 값과 같다 (정규화는 TrainOnlyScaler 로 강제)
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

FORBIDDEN = [r"is_laundering", r"^label", r"_label$", r"label_", r"pattern", r"^group", r"group_", r"^split$",
             r"^y$", r"^y_", r"first_seen"]


def check_feature_names(cols) -> list[str]:
    return [c for c in cols if any(re.search(p, c) for p in FORBIDDEN)]


def check_feature_files(env_dir: Path) -> dict:
    """f_*.parquet 스키마에 금지 컬럼이 있는지(데이터를 읽지 않고 스키마만)."""
    out = {}
    for fp in sorted(Path(env_dir).glob("f_*.parquet")):
        names = [c for c in pq.read_schema(fp).names if c != "tx_id"]
        out[fp.name] = {"n_cols": len(names), "forbidden": check_feature_names(names)}
    return {"files": out, "ok": all(not v["forbidden"] for v in out.values())}


def recount_strict_prior(base: pl.LazyFrame, env_dir: Path, n_sample: int = 300, seed: int = 42,
                         splits=("val",)) -> dict:
    """표본 거래의 저장된 이력 특성을 원본 거래에서 직접 다시 세어 비교(완전 독립 구현)."""
    feats = ["src_out_cnt", "src_out_cnt_1440m", "dst_in_cnt", "dst_in_cnt_1440m"]
    lab = pl.scan_parquet(Path(env_dir) / "labels.parquet").select("tx_id", pl.col("split").cast(pl.String))
    ids = (lab.filter(pl.col("split").is_in(list(splits))).select("tx_id").collect()["tx_id"]
           .sample(n_sample, seed=seed).sort())
    q = base.select("tx_id", "t", "src", "dst").filter(pl.col("tx_id").is_in(ids.implode())).collect()
    stored = (pl.scan_parquet(Path(env_dir) / "f_src.parquet").select("tx_id", *feats[:2])
              .join(pl.scan_parquet(Path(env_dir) / "f_dst.parquet").select("tx_id", *feats[2:]), on="tx_id")
              .join(pl.scan_parquet(Path(env_dir) / "f_pair.parquet").select("tx_id", "pair_cnt"), on="tx_id")
              .filter(pl.col("tx_id").is_in(ids.implode())).collect())
    srcs, dsts = q["src"].unique().implode(), q["dst"].unique().implode()
    ev_src = base.select("tx_id", "t", "src", "dst").filter(pl.col("src").is_in(srcs)).collect()
    ev_dst = base.select("tx_id", "t", "src", "dst").filter(pl.col("dst").is_in(dsts)).collect()
    rows = []
    for r in q.iter_rows(named=True):
        t, s, d = r["t"], r["src"], r["dst"]
        es = ev_src.filter(pl.col("src") == s)
        ed = ev_dst.filter(pl.col("dst") == d)
        rows.append({
            "tx_id": r["tx_id"],
            "src_out_cnt": es.filter(pl.col("t") < t).height,
            "src_out_cnt_1440m": es.filter((pl.col("t") < t) & (pl.col("t") >= t - 1440)).height,
            "dst_in_cnt": ed.filter(pl.col("t") < t).height,
            "dst_in_cnt_1440m": ed.filter((pl.col("t") < t) & (pl.col("t") >= t - 1440)).height,
            "pair_cnt": es.filter((pl.col("dst") == d) & (pl.col("t") < t)).height,
            "same_minute_src_other": es.filter((pl.col("t") == t) & (pl.col("tx_id") != r["tx_id"])).height,
        })
    rc = pl.DataFrame(rows).sort("tx_id")
    st = stored.sort("tx_id")
    mism = {c: int((rc[c].cast(pl.Float64).to_numpy() != st[c].cast(pl.Float64).to_numpy()).sum())
            for c in [*feats, "pair_cnt"]}
    return {"n_sample": rc.height, "splits": list(splits), "mismatches": mism, "ok": not any(mism.values()),
            "tx_with_same_minute_src_tx": int((rc["same_minute_src_other"] > 0).sum()),
            "note": "같은 분 거래가 있는 표본에서도 저장값 = 엄격히 이전 거래 수이면 같은 시각 거래가 제외된 것"}


def future_invariance(base: pl.LazyFrame, nodes: pl.DataFrame, env_dir: Path, base_cols: list[str],
                      cut_day: int = 2, groups=("src", "dst", "pair", "snap")) -> dict:
    """cut_day 이전 거래만으로 특성을 다시 만들고, 저장된(전체 기간으로 만든) 특성과 비교."""
    from .build import build_features
    sub = base.select(base_cols).filter(pl.col("day") < cut_day).collect()
    ids = sub["tx_id"].implode()
    out = {"cut_day": cut_day, "rows_compared": sub.height, "mismatched_columns": {}}
    with tempfile.TemporaryDirectory() as td:
        build_features(sub, nodes, Path(td) / "A", log=lambda *_: None)
        del sub
        for g in groups:
            a = pl.scan_parquet(Path(env_dir) / f"f_{g}.parquet").filter(pl.col("tx_id").is_in(ids)).collect().sort("tx_id")
            b = pl.read_parquet(Path(td) / "A" / f"f_{g}.parquet").sort("tx_id")
            if a.height != b.height:
                out["mismatched_columns"][f"{g}:rows"] = abs(a.height - b.height)
                continue
            for c in b.columns:
                x = np.nan_to_num(a[c].cast(pl.Float64).to_numpy(), nan=-7.7)
                y = np.nan_to_num(b[c].cast(pl.Float64).to_numpy(), nan=-7.7)
                n = int((~np.isclose(x, y, rtol=1e-5, atol=1e-6)).sum())
                if n:
                    out["mismatched_columns"][f"{g}:{c}"] = n
    out["ok"] = not out["mismatched_columns"]
    return out


def train_only_statistics(base: pl.LazyFrame, meta: dict) -> dict:
    """환율 · 범주 사전이 적합 날짜만으로 정해졌는지: 그 날짜로 다시 구한 값과 meta 의 값 비교.
    적합 날짜는 meta["fit_days"], 없으면(옛 meta) common_v1 학습일 FIT_DAYS(9/2~5)로 본다."""
    from ..data.prepare import FIT_DAYS
    from .fx import estimate_usd_rates
    a, b = meta.get("fit_days", FIT_DAYS)
    tr = (base.filter(pl.col("day").is_between(a, b))
          .select("payment_currency", "receiving_currency", "amount_paid", "amount_received", "payment_format").collect())
    r = estimate_usd_rates(tr)
    stored = {d["currency"]: d["usd_per_unit"] for d in meta["fx_rates_train"]}
    diff = {c: (v, stored.get(c)) for c, v in zip(r["currency"], r["usd_per_unit"])
            if stored.get(c) is None or not np.isclose(v, stored[c], rtol=1e-6)}
    diff |= {c: (None, v) for c, v in stored.items() if c not in set(r["currency"])}  # 적합 날짜에 없는 통화
    vocab_ok = {}
    for c, v in meta.get("category_vocab", {}).items():
        vocab_ok[c] = sorted(tr[c].cast(pl.String).unique().to_list()) == v
    # 참고: 전체 기간으로 추정했다면 얼마나 달랐을지
    allr = estimate_usd_rates(base.select("payment_currency", "receiving_currency", "amount_paid", "amount_received"))
    j = allr.join(r, on="currency", suffix="_fit")  # 적합 날짜에 없던 통화는 비교에서 빠짐
    max_rel = float(np.max(np.abs(j["usd_per_unit"].to_numpy() / j["usd_per_unit_fit"].to_numpy() - 1)))
    return {"fit_days": [int(a), int(b)], "fx_currencies": r.height, "fx_mismatch_vs_meta": diff, "vocab_train_only": vocab_ok,
            "fx_rel_diff_if_full_period": max_rel,
            "ok": not diff and all(vocab_ok.values())}
