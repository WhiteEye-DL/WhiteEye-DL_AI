"""서비스(BE·FE) 연동용 작은 샘플 데이터 — Val 첫날(2022-09-07) 하루치. Test 구간은 쓰지 않는다.

입력: 공통 데이터(processed · derived) + 기준 모델 Val 예측(outputs/runs/<data_version>/<실험>/pred_val.parquet)
출력: <work>/derived/<dataset>/service_sample/
  transactions.parquet · scores.parquet · rule_hits.parquet · related.parquet · daily_queue_k500.parquet
  model_card.json · preview_top20.json(FE 확인용)
  eval_only/labels.parquet   ← 평가 전용(서비스 폴더와 분리. BE 는 읽지 않는다)
스키마는 whiteeye.service.schema (제안 v0.1). 규칙은 모의 규칙(실제 은행 규칙 아님).

사용: python scripts/make_service_sample.py --run lgbm_relhist [--day 6] [--k 500]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from whiteeye.baselines.rules import RULE_INPUTS, fit_rules, rule_flags  # noqa: E402
from whiteeye.features.loader import columns_frame, load_matrix  # noqa: E402
from whiteeye.service.schema import SCHEMAS, account_id, rank_in_day, validate  # noqa: E402
from whiteeye.utils import env_dir, load_config, processed_dir, root_dir, save_json, work_dir  # noqa: E402

RULE_TEXT = {  # 모의 규칙 화면 문구 (임계값은 Train 99백분위)
    "high_amount": ("R-01", "평소보다 큰 금액의 송금 (Train 상위 1%)"),
    "fan_out_24h": ("R-02", "24시간 안에 여러 번 보낸 송금 (Train 상위 1%)"),
    "fan_in_24h": ("R-03", "24시간 안에 여러 번 받은 계좌 (Train 상위 1%)"),
    "amount_spike_vs_src": ("R-04", "보내는 계좌의 평소 금액보다 크게 늘어난 송금"),
    "dst_activity_spike": ("R-05", "받는 계좌의 최근 활동 급증"),
    "new_account": ("R-06", "처음 보는 계좌가 낀 거래"),
    "round_trip": ("R-07", "이전에 반대 방향 거래가 있던 계좌쌍"),
}


def iso(col: str) -> pl.Expr:
    return pl.col(col).dt.strftime("%Y-%m-%dT%H:%M:00")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="lgbm_relhist")
    ap.add_argument("--day", type=int, default=6)
    ap.add_argument("--k", type=int, default=500)
    ap.add_argument("--n-anchor", type=int, default=100)
    a = ap.parse_args()
    dcfg = load_config("data")
    proc, env, wd = processed_dir(dcfg), env_dir("A", dcfg), work_dir(dcfg)
    man = json.loads((wd / "data_manifest.json").read_text("utf-8"))
    run_dir = root_dir("outputs", dcfg) / "runs" / man["data_version"] / a.run
    out = wd / "service_sample"
    (out / "eval_only").mkdir(parents=True, exist_ok=True)
    base = pl.scan_parquet(proc / "base.parquet")
    day_tx = base.filter(pl.col("day") == a.day).collect()
    if day_tx["split"].cast(pl.String).unique().to_list() != ["val"]:
        raise SystemExit("Val 구간 날짜만 허용")
    raw = pl.scan_parquet(Path(str(proc).replace("processed", "interim")).parent / f"{dcfg['dataset']}_trans.parquet")
    acc = raw.filter(pl.col("tx_id").is_in(day_tx["tx_id"].implode())).select("tx_id", "from_account", "to_account").collect()
    tx = (day_tx.join(acc, on="tx_id", how="left").sort("tx_id").select(
        pl.col("tx_id").cast(pl.Int64), iso("timestamp").alias("event_time"),
        pl.col("timestamp").dt.strftime("%Y-%m-%d").alias("day"),
        pl.col("from_bank_id").cast(pl.Int64), "from_account",
        account_id(pl.col("from_bank_id"), pl.col("from_account")).alias("from_account_id"),
        pl.col("to_bank_id").cast(pl.Int64), "to_account",
        account_id(pl.col("to_bank_id"), pl.col("to_account")).alias("to_account_id"),
        "amount_paid", pl.col("payment_currency").cast(pl.String), "amount_received",
        pl.col("receiving_currency").cast(pl.String), pl.col("amount_paid_usd").cast(pl.Float64).alias("amount_usd_est"),
        pl.col("payment_format").cast(pl.String)))
    date = tx["day"][0]
    # scores: 그날 전체 거래
    pred = pl.read_parquet(run_dir / "pred_val.parquet").filter(pl.col("tx_id").is_in(tx["tx_id"].cast(pl.UInt32).implode()))
    model_run_id = f"{a.run}_s42_{man['data_version']}"
    sc = (pred.select(pl.col("tx_id").cast(pl.Int64), pl.col("score").alias("score_raw"))
          .with_columns(pl.lit(date).alias("day"), pl.lit(model_run_id).alias("model_run_id"),
                        (1 / (1 + (-pl.col("score_raw")).exp())).alias("score_prob")))
    sc = sc.with_columns(rank_in_day(sc).alias("rank_in_day"))
    sc = sc.with_columns(pl.when(pl.col("rank_in_day") <= a.k).then(pl.lit("top_k")).otherwise(pl.lit("rest")).alias("risk_band"))
    sc = sc.select(list(SCHEMAS["scores"])).sort("tx_id")
    # 모의 규칙: 임계값은 Train 에서만
    Xtr, _ = load_matrix(env, ["train"], RULE_INPUTS)
    th = fit_rules(columns_frame(Xtr, RULE_INPUTS, RULE_INPUTS))
    del Xtr
    Xv, mv = load_matrix(env, ["val"], RULE_INPUTS)
    keep = mv["day"] == a.day
    fl = rule_flags(columns_frame(Xv[keep], RULE_INPUTS, RULE_INPUTS), th).with_columns(
        pl.Series("tx_id", mv["tx_id"][keep].astype(np.int64)))
    rh = (fl.unpivot(index="tx_id", variable_name="rule", value_name="hit").filter(pl.col("hit") == 1)
          .with_columns(pl.col("rule").str.replace("^rule_", ""))
          .with_columns(pl.col("rule").replace_strict({k: v[0] for k, v in RULE_TEXT.items()}).alias("rule_id"),
                        pl.col("rule").replace_strict({k: v[1] for k, v in RULE_TEXT.items()}).alias("reason_text"),
                        pl.lit(date).alias("day"), pl.lit("mock-v1").alias("rule_version"))
          .select(list(SCHEMAS["rule_hits"])).sort(["tx_id", "rule_id"]))
    # 관련 거래(simple_direct, as_of = anchor event_time — 가장 엄격한 안 1)
    anchors = sc.filter(pl.col("rank_in_day") <= a.n_anchor).join(day_tx.select(pl.col("tx_id").cast(pl.Int64), "t", "src", "dst"), on="tx_id")
    accts = pl.concat([anchors["src"], anchors["dst"]]).unique().implode()
    hist = base.filter((pl.col("day") <= a.day) & (pl.col("dst").is_in(accts) | pl.col("src").is_in(accts))).select(
        pl.col("tx_id").cast(pl.Int64), "t", "src", "dst", "timestamp").collect()
    rel = []
    for r in anchors.iter_rows(named=True):
        for direction, col, acct in (("in", "dst", r["src"]), ("out", "src", r["dst"])):
            h = hist.filter((pl.col(col) == acct) & (pl.col("t") < r["t"]) & (pl.col("tx_id") != r["tx_id"]))
            h = h.sort(["t", "tx_id"], descending=[True, False]).head(5)
            for x in h.iter_rows(named=True):
                rel.append({"anchor_tx_id": r["tx_id"], "related_tx_id": x["tx_id"], "direction": direction,
                            "score": 1.0 / (1.0 + (r["t"] - x["t"]) / 60.0)})
    as_of = dict(zip(tx["tx_id"].to_list(), tx["event_time"].to_list()))
    related = (pl.DataFrame(rel).sort(["anchor_tx_id", "score", "related_tx_id"], descending=[False, True, False])
               .with_columns(pl.int_range(1, pl.len() + 1).over("anchor_tx_id").cast(pl.Int32).alias("rank"),
                             pl.lit("simple_direct").alias("method"),
                             pl.col("anchor_tx_id").replace_strict(as_of).alias("as_of_time"),
                             pl.lit(1, pl.Int8).alias("hop"))
               .select(list(SCHEMAS["related"])))
    # 일별 목록 (가) 통합 방식
    hits = rh.group_by("tx_id").agg(pl.col("rule_id").sort().alias("rule_hits"))
    q = (sc.join(hits, on="tx_id", how="left")
         .filter((pl.col("rank_in_day") <= a.k) | pl.col("rule_hits").is_not_null())
         .with_columns(pl.col("rule_hits").fill_null(pl.lit([], pl.List(pl.String))),
                       (pl.col("rank_in_day") <= a.k).alias("in_queue"), pl.lit("ga").alias("mode"),
                       pl.lit(a.k, pl.Int32).alias("k"), pl.col("rank_in_day").alias("rank"))
         .select(list(SCHEMAS["daily_queue"])).sort("rank"))
    files = {"transactions": tx, "scores": sc, "rule_hits": rh, "related": related, "daily_queue": q}
    errs = {n: validate(n, df) for n, df in files.items()}
    # 관련 거래의 시각 조건 확인: 모두 as_of_time 미만
    ev_time = base.filter(pl.col("tx_id").is_in(related["related_tx_id"].cast(pl.UInt32).implode())).select(
        pl.col("tx_id").cast(pl.Int64).alias("related_tx_id"), iso("timestamp").alias("rt")).collect()
    chk = related.join(ev_time, on="related_tx_id")
    if (chk["rt"] >= chk["as_of_time"]).any():
        errs["related"].append("as_of_time 이후 거래 포함")
    if any(errs.values()):
        raise SystemExit(f"스키마 검사 실패: {errs}")
    for n, df in files.items():
        df.write_parquet(out / f"{n}{'_k' + str(a.k) if n == 'daily_queue' else ''}.parquet")
    # 평가 전용(분리 폴더)
    ev = pl.read_parquet(wd / "eval_val.parquet").filter(pl.col("day") == a.day)
    ev.select(pl.col("tx_id").cast(pl.Int64), "is_laundering", pl.lit("val").alias("split"), "group_id", "pattern_type") \
        .write_parquet(out / "eval_only" / "labels.parquet")
    met = json.loads((run_dir / "metrics.json").read_text("utf-8"))
    cfgj = json.loads((run_dir / "config.json").read_text("utf-8"))
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = None
    card = {"model_run_id": model_run_id, "exp_id": None, "model_name": cfgj["spec"]["model"],
            "dataset": dcfg["dataset"], "env": "A", "data_version": man["data_version"],
            "raw_hash": man["raw_hash"], "split_days": json.loads((proc / "meta.json").read_text("utf-8"))["split_days"],
            "seed": cfgj["seed"], "train_config": {"spec": cfgj["spec"], "params": cfgj["model_params"]},
            "score_definition": "LightGBM raw margin (logit). score_prob = sigmoid(score_raw) — 음성 줄이기로 학습해 확률 보정 안 됨, 표시용만",
            "feature_as_of": "거래 event_time 엄격히 이전(같은 분 제외), 그래프 통계는 전날까지",
            "val_metrics": {"headline": met["headline"], "at_k_500": met["at_k"]["500"]},
            "test_metrics": None, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S+09:00"), "code_commit": commit,
            "note": "AI 작성 샘플. 무튜닝 기준 모델 — 최종 모델 아님. 규칙은 모의 규칙."}
    save_json(card, out / "model_card.json")
    prev = (q.head(20).join(tx, on="tx_id").join(sc.select("tx_id", "score_prob"), on="tx_id")
            .select("rank", "tx_id", "event_time", "from_account_id", "to_account_id", "amount_usd_est",
                    "payment_format", "score_raw", "score_prob", "rule_hits").sort("rank"))
    (out / "preview_top20.json").write_text(json.dumps(prev.to_dicts(), ensure_ascii=False, indent=1), "utf-8")
    summary = {n: df.height for n, df in files.items()} | {"day": date, "model_run_id": model_run_id,
                                                          "rules_fired": rh.group_by("rule_id").len().sort("rule_id").to_dicts(),
                                                          "queue_out_of_k_rule_alerts": int((~q["in_queue"]).sum())}
    save_json(summary, out / "summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
