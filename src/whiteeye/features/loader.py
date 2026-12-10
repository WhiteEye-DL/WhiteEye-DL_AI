"""메모리 절약형 특성 로더.

기존 `build.load_features` 는 모든 그룹을 tx_id 로 6번 조인해 DataFrame 을 만든다 → HI-Small 3개 구간을
한꺼번에 올리면 RSS 약 4.1GB(실측). 이 로더는
  1) 필요한 컬럼만 읽고(Parquet 컬럼 프로젝션),
  2) 같은 환경의 f_*.parquet 은 모두 tx_id 오름차순·같은 행 수이므로 조인 대신 '가로 결합'을 쓰고
     (첫 실행 시 tx_id 정렬·행 수 일치 여부를 검사),
  3) 구간(split) 필터를 Parquet 읽기 단계에 적용하고,
  4) Float32 행렬 하나와 작은 메타 배열만 반환한다(polars DataFrame 은 즉시 해제).
"""
from __future__ import annotations

import gc
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from .build import FEATURE_GROUPS, LABEL_AND_META

META_COLS = ["tx_id", "day", "t", "is_laundering", "src", "dst", "from_bank_id", "to_bank_id"]


@lru_cache(maxsize=32)
def group_columns(env_dir: str) -> dict[str, list[str]]:
    """그룹별 특성 컬럼 이름(데이터를 읽지 않고 Parquet 스키마만 확인)."""
    out = {}
    for g in FEATURE_GROUPS:
        fp = Path(env_dir) / f"f_{g}.parquet"
        if fp.exists():
            out[g] = [c for c in pq.read_schema(fp).names if c != "tx_id" and c not in LABEL_AND_META]
    return out


def all_feature_columns(env_dir: Path) -> list[str]:
    return [c for cols in group_columns(str(env_dir)).values() for c in cols]


@lru_cache(maxsize=32)
def _check_aligned(env_dir: str) -> bool:
    """모든 f_*.parquet 과 labels.parquet 의 행 수가 같고 tx_id 가 같은지 확인(가로 결합 전제)."""
    env = Path(env_dir)
    n = pq.ParquetFile(env / "labels.parquet").metadata.num_rows
    ref = pl.scan_parquet(env / "labels.parquet").select("tx_id")
    for g in group_columns(env_dir):
        fp = env / f"f_{g}.parquet"
        if pq.ParquetFile(fp).metadata.num_rows != n:
            raise ValueError(f"{fp} 행 수 불일치")
        same = pl.concat([ref, pl.scan_parquet(fp).select(pl.col("tx_id").alias("tx_id_g"))], how="horizontal") \
            .select((pl.col("tx_id") == pl.col("tx_id_g")).all()).collect().item()
        if not same:
            raise ValueError(f"{fp} 의 tx_id 순서가 labels 와 다름 → build_features 재실행 필요")
    return True


def load_matrix(env_dir: Path, splits, cols: list[str], neg_rate: float | None = None, seed: int = 42,
                meta_cols=("tx_id", "day", "t", "is_laundering")) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(X: float32 [n, len(cols)], meta: {컬럼: 1차원 배열}) 반환.

    neg_rate: train 음성 언더샘플링 비율(tx_id 해시 기반, 재현 가능). val/test 에는 쓰지 말 것.
    """
    env = Path(env_dir)
    _check_aligned(str(env))
    gcols = group_columns(str(env))
    parts = [pl.scan_parquet(env / "labels.parquet").select(list(dict.fromkeys([*meta_cols, "split"])))]
    for g, gc_ in gcols.items():
        need = [c for c in cols if c in gc_]
        if need:
            parts.append(pl.scan_parquet(env / f"f_{g}.parquet").select([pl.col(c).cast(pl.Float32) for c in need]))
    missing = set(cols) - {c for p in gcols.values() for c in p}
    if missing:
        raise KeyError(f"없는 특성: {sorted(missing)}")
    lf = pl.concat(parts, how="horizontal").filter(pl.col("split").cast(pl.String).is_in(list(splits)))
    if neg_rate:
        lf = lf.filter((pl.col("is_laundering") == 1) | ((pl.col("tx_id").hash(seed) % 10_000) < int(neg_rate * 10_000)))
    df = lf.select(list(meta_cols) + cols).collect()
    meta = {c: df[c].to_numpy() for c in meta_cols}
    X = df.select(cols).to_numpy()  # Float32 컬럼만 → float32 단일 복사, null → NaN
    del df
    gc.collect()
    if X.dtype != np.float32:
        X = X.astype(np.float32, copy=False)
    return np.ascontiguousarray(X), meta


def columns_frame(X: np.ndarray, cols: list[str], names: list[str]) -> pl.DataFrame:
    """행렬에서 일부 컬럼만 polars 로(규칙 모델 등). NaN → null 로 변환(polars 는 NaN 을 가장 큰 값으로 비교함)."""
    idx = {c: i for i, c in enumerate(cols)}
    return pl.DataFrame({n: pl.Series(n, X[:, idx[n]], nan_to_null=True) for n in names})
