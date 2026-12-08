"""데이터 버전 · 해시 매니페스트.

data_version = "<dataset>-<raw 해시 8자>-<설정 해시 8자>"
  raw 해시  : 원본 CSV · Patterns · accounts 파일 SHA-256 을 모은 해시 (원본이 같으면 같음)
  설정 해시 : configs/data.yaml 의 split · features · ids (전처리 결과를 바꾸는 항목만)
processed 파일은 크기 · 행 수 · SHA-256 을 기록해 '같은 버전인데 파일이 다른' 경우를 잡는다.
해시 계산 결과는 (경로, 크기, 수정 시각) 기준으로 캐시해 다시 계산하지 않는다.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..utils import sha256_file, sha256_obj

VERSION_KEYS = ("dataset", "split", "features", "ids")


def _cached_hash(fp: Path, cache: dict) -> str:
    st = fp.stat()
    key = f"{fp.resolve()}|{st.st_size}|{int(st.st_mtime)}"
    if key not in cache:
        cache[key] = sha256_file(fp)
    return cache[key]


def file_record(fp: Path, cache: dict, with_rows: bool = True) -> dict:
    rec = {"path": str(fp), "bytes": fp.stat().st_size, "sha256": _cached_hash(fp, cache)}
    if with_rows and fp.suffix == ".parquet":
        import pyarrow.parquet as pq
        rec["rows"] = pq.ParquetFile(fp).metadata.num_rows
    return rec


def build_manifest(cfg: dict, raw_files: list[Path], processed_files: list[Path], cache_fp: Path) -> dict:
    cache = json.loads(cache_fp.read_text("utf-8")) if cache_fp.exists() else {}
    raw = {fp.name: file_record(fp, cache, False) for fp in raw_files if fp.exists()}
    missing = [fp.name for fp in raw_files if not fp.exists()]
    proc = {str(fp.relative_to(fp.parents[1])): file_record(fp, cache) for fp in processed_files if fp.exists()}
    cache_fp.parent.mkdir(parents=True, exist_ok=True)
    cache_fp.write_text(json.dumps(cache, indent=1), "utf-8")
    raw_hash = sha256_obj({k: v["sha256"] for k, v in sorted(raw.items())})
    cfg_hash = sha256_obj({k: cfg.get(k) for k in VERSION_KEYS})
    return {"data_version": f"{cfg['dataset']}-{raw_hash[:8]}-{cfg_hash[:8]}",
            "raw_hash": raw_hash, "config_hash": cfg_hash, "config_subset": {k: cfg.get(k) for k in VERSION_KEYS},
            "raw_files": raw, "raw_missing": missing, "processed_files": proc}
