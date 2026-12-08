"""공통 데이터 환경 준비 — 원본 검증 → (필요 시) 전처리 → 그룹표 → 평가 프레임 → 데이터 버전.

이미 전처리된 processed 가 source 루트에 있으면 **다시 만들지 않고 읽기만** 한다(기존 결과 보존).
없으면 --build 로 같은 코드를 실행해 work 루트에 만든다(Colab · Kaggle 첫 실행용).

출력 (work 루트/derived/<dataset>/)
  raw_validation.json   원본 검증 결과
  groups.parquet        그룹(패턴 사건) 표
  tx_groups.parquet     거래 → 그룹
  eval_train.parquet · eval_val.parquet   평가기 입력(라벨 · 그룹 · FP/FN 분해 속성) — 평가 전용
  data_manifest.json    data_version · 파일 해시

사용: python scripts/prepare_common_data.py [--build] [--skip-raw-hash]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from whiteeye.data.groups import build_group_tables, eval_frame  # noqa: E402
from whiteeye.data.io import RAW_COLUMNS  # noqa: E402
from whiteeye.data.version import build_manifest  # noqa: E402
from whiteeye.utils import (check_resources, data_path, load_config, processed_dir, save_json, set_seed,  # noqa: E402
                            timer, work_dir)


def validate_raw(raw_dir: Path, ds: str, interim: Path) -> dict:
    trans = raw_dir / f"{ds}_Trans.csv"
    with open(trans, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    out = {"file": trans.name, "header_ok": header == RAW_COLUMNS}
    lf = pl.scan_csv(trans, has_header=False, skip_rows=1, infer_schema=False)
    cols = lf.collect_schema().names()
    stats = lf.select(pl.len().alias("rows"),
                      *[pl.col(c).is_null().sum().alias(f"null_{i}") for i, c in enumerate(cols)],
                      pl.col(cols[0]).min().alias("ts_min"), pl.col(cols[0]).max().alias("ts_max"),
                      (pl.col(cols[10]) == "1").sum().alias("pos"),
                      pl.col(cols[10]).n_unique().alias("label_values")).collect().to_dicts()[0]
    out.update(rows=stats["rows"], positives=stats["pos"], label_values=stats["label_values"],
               ts_min=stats["ts_min"], ts_max=stats["ts_max"],
               null_cells=sum(v for k, v in stats.items() if k.startswith("null_")))
    # 계좌 ID: 계좌번호만으로 유일하지 않은지(은행+계좌 키가 필요한 이유) 확인
    acc = pl.concat([lf.select(pl.col(cols[1]).cast(pl.Int64).alias("b"), pl.col(cols[2]).alias("a")),
                     lf.select(pl.col(cols[3]).cast(pl.Int64).alias("b"), pl.col(cols[4]).alias("a"))]).unique().collect()
    out["accounts_bank_account_keys"] = acc.height
    out["account_numbers_unique"] = acc["a"].n_unique()
    out["account_numbers_in_multiple_banks"] = int(acc.group_by("a").len().filter(pl.col("len") > 1).height)
    # tx_id = 원본 행 순번: interim Parquet 이 있으면 행 수와 앞뒤 5행이 원본과 같은지
    ip = interim / f"{ds}_trans.parquet"
    if ip.exists():
        it = pl.scan_parquet(ip)
        n_i = it.select(pl.len()).collect().item()
        head_raw = lf.head(5).collect()
        head_int = it.head(5).select("tx_id", "from_account", "to_account", "amount_paid").collect()
        tail_raw = lf.tail(5).collect()
        tail_int = it.tail(5).select("tx_id", "from_account", "amount_paid").collect()
        out["tx_id_check"] = {
            "interim_rows_equal_raw": n_i == stats["rows"],
            "head_match": head_int["from_account"].to_list() == head_raw[cols[2]].to_list()
            and head_int["tx_id"].to_list() == list(range(5)),
            "tail_match": tail_int["from_account"].to_list() == tail_raw[cols[2]].to_list()
            and tail_int["tx_id"].to_list() == list(range(n_i - 5, n_i)),
        }
    out["ok"] = bool(out["header_ok"] and out["null_cells"] == 0 and out["label_values"] == 2
                     and all(out.get("tx_id_check", {"x": True}).values()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="processed 가 없을 때 전처리를 work 루트에 실행")
    ap.add_argument("--skip-raw", action="store_true", help="원본 CSV 검증 생략(원본이 없는 환경)")
    a = ap.parse_args()
    cfg = load_config("data")
    set_seed(cfg["seed"])
    ds = cfg["dataset"]
    raw_dir, interim = data_path("raw", cfg), data_path("interim", cfg)
    proc = processed_dir(cfg)
    out = work_dir(cfg)
    timing: dict = {}
    print("source processed:", proc, "| work:", out)
    if not a.skip_raw:
        with timer("validate_raw", timing):
            rv = validate_raw(raw_dir, ds, interim)
        save_json(rv, out / "raw_validation.json")
        print(json.dumps(rv, ensure_ascii=False, indent=1))
    if not (proc / "base.parquet").exists():
        if not a.build:
            raise SystemExit(f"{proc}/base.parquet 없음 → --build 로 전처리 실행")
        check_resources(cfg["resources"]["heavy"]["min_free_ram_gb"], cfg["resources"]["heavy"]["min_free_disk_gb"], out)
        from whiteeye.data.prepare import build_base
        from whiteeye.features.build import build_features
        proc = out.parent.parent / "processed" / ds
        proc.mkdir(parents=True, exist_ok=True)
        with timer("build_base", timing):
            base, nodes, meta = build_base(interim / f"{ds}_trans.parquet", interim / f"{ds}_accounts.parquet", cfg["split"])
            pt = interim / f"{ds}_pattern_tx.parquet"
            if pt.exists():
                base = base.join(pl.read_parquet(pt).select("tx_id", "pattern_id", "pattern_type"), on="tx_id", how="left")
            base.write_parquet(proc / "base.parquet"); nodes.write_parquet(proc / "nodes.parquet")
            save_json(meta, proc / "meta.json")
        with timer("build_features_env_A", timing):
            build_features(base.drop("pattern_id", "pattern_type", strict=False), nodes.select("node", "bank_id", "entity_type"),
                           proc / "env_A")
        del base
    base = pl.scan_parquet(proc / "base.parquet")
    with timer("groups", timing):
        groups, txg = build_group_tables(base, pl.read_parquet(interim / f"{ds}_pattern_tx.parquet"),
                                         raw_dir / f"{ds}_Patterns.txt")
        groups.write_parquet(out / "groups.parquet"); txg.write_parquet(out / "tx_groups.parquet")
    labels = pl.scan_parquet(proc / "env_A" / "labels.parquet")
    with timer("eval_frames", timing):
        for s in ("train", "val"):
            eval_frame(labels, txg, base, (s,)).write_parquet(out / f"eval_{s}.parquet")
    # 그룹 요약
    gs = {"n_groups": groups.height, "by_first_split": groups.group_by("first_split").len().sort("first_split").to_dicts(),
          "first_seen_in_val": int(groups.filter((pl.col("n_val") > 0) & pl.col("first_seen_group")).height),
          "groups_in_val": int(groups.filter(pl.col("n_val") > 0).height),
          "size_quantiles": groups["group_size"].quantile(0.5), "size_max": groups["group_size"].max(),
          "matched_lt_size": int(groups.filter(pl.col("n_matched") < pl.col("group_size")).height)}
    pos = base.group_by(pl.col("split").cast(pl.String)).agg(
        (pl.col("is_laundering") == 1).sum().alias("pos"),
        ((pl.col("is_laundering") == 1) & pl.col("pattern_id").is_null()).sum().alias("pos_ungrouped")).collect()
    gs["positives_by_split"] = pos.sort("split").to_dicts()
    save_json(gs, out / "group_summary.json")
    print(json.dumps(gs, ensure_ascii=False, indent=1, default=str))
    raw_files = [raw_dir / f for f in cfg["raw_files"][ds]]
    proc_files = sorted([proc / "base.parquet", proc / "nodes.parquet", *(proc / "env_A").glob("*.parquet")])
    with timer("manifest_hash", timing):
        man = build_manifest(cfg, raw_files, proc_files, out.parent / "_hash_cache.json")
    man["derived_files"] = {p.name: {"rows": pl.scan_parquet(p).select(pl.len()).collect().item()}
                            for p in sorted(out.glob("*.parquet"))}
    man["source_processed_dir"] = str(proc)
    man["timing"] = timing
    save_json(man, out / "data_manifest.json")
    print("data_version:", man["data_version"])


if __name__ == "__main__":
    main()
