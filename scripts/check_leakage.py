"""실제 데이터 누수 자동 점검 (whiteeye.features.leakage). 결과: outputs/checks/leakage_<data_version>.json

사용: python scripts/check_leakage.py [--cut-day 2] [--n-sample 300] [--skip-future]
실패 항목이 있으면 종료 코드 1.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from whiteeye.features.leakage import (check_feature_files, future_invariance, recount_strict_prior,  # noqa: E402
                                       train_only_statistics)
from whiteeye.utils import env_dir, load_config, processed_dir, root_dir, save_json, timer, work_dir  # noqa: E402

BASE_COLS = ["tx_id", "timestamp", "t", "day", "split", "src", "dst", "from_bank_id", "to_bank_id", "amount_paid",
             "amount_paid_usd", "amount_received_usd", "payment_currency", "receiving_currency", "payment_format_code",
             "payment_currency_code", "receiving_currency_code", "is_laundering"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut-day", type=int, default=2)
    ap.add_argument("--n-sample", type=int, default=300)
    ap.add_argument("--skip-future", action="store_true")
    a = ap.parse_args()
    cfg = load_config("data")
    proc, env = processed_dir(cfg), env_dir("A", cfg)
    man = json.loads((work_dir(cfg) / "data_manifest.json").read_text("utf-8"))
    base = pl.scan_parquet(proc / "base.parquet")
    meta = json.loads((proc / "meta.json").read_text("utf-8"))
    res, timing = {"data_version": man["data_version"]}, {}
    with timer("label_columns", timing):
        res["1_label_columns"] = check_feature_files(env)
    with timer("strict_prior_recount", timing):
        res["2_same_time_and_prior"] = recount_strict_prior(base, env, a.n_sample, cfg["seed"], ("val",))
    with timer("train_only_stats", timing):
        res["3_train_only_statistics"] = train_only_statistics(base, meta)
    if not a.skip_future:
        nodes = pl.read_parquet(proc / "nodes.parquet", columns=["node", "bank_id", "entity_type"])
        with timer("future_invariance", timing):
            res["4_future_invariance"] = future_invariance(base, nodes, env, BASE_COLS, a.cut_day)
    res["timing"] = timing
    res["all_ok"] = all(v.get("ok", True) for k, v in res.items() if isinstance(v, dict) and k[0].isdigit())
    fp = root_dir("outputs", cfg) / "checks" / f"leakage_{man['data_version']}.json"
    save_json(res, fp)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str)[:4000])
    print("saved:", fp)
    sys.exit(0 if res["all_ok"] else 1)


if __name__ == "__main__":
    main()
