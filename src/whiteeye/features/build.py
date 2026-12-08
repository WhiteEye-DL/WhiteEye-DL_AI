"""환경(A: 전체 거래망 / B: 금융기관별 제한 거래망)별 특성 생성 파이프라인.

특성은 그룹별 Parquet 로 저장한다(메모리 절감): tx, src, dst, pair, snap, static
모든 파일은 tx_id 오름차순으로 정렬되어 있으며 tx_id 로 결합한다.
"""
from __future__ import annotations

import gc
from pathlib import Path

import polars as pl

from ..graph.snapshot import compute_snapshot_features
from .history import (_tables, compute_account_features,
                      compute_pair_features, transaction_features)

LABEL_AND_META = {"tx_id", "is_laundering", "split", "timestamp", "t", "day", "src", "dst",
                  "from_bank_id", "to_bank_id", "pattern_id", "pattern_type"}


def restrict_to_bank(base: pl.DataFrame, bank_id: int) -> pl.DataFrame:
    """환경 B: bank_id 가 송신 또는 수신 금융기관으로 참여한 거래만 관측.
    (자행 내부, 자행→타행, 타행→자행 포함 / 타행 간 거래 제외)"""
    return base.filter((pl.col("from_bank_id") == bank_id) | (pl.col("to_bank_id") == bank_id))


# 2026-12-09: entity_vocab 인자 추가 — 데이터셋마다 사전을 새로 만들면 LI-Small 에서 코드가 밀림
# (LI 에는 Country·Direct 유형이 없음). 인자를 주지 않으면 기존과 동일하게 동작(HI 결과 불변).
def static_features(base: pl.DataFrame, nodes: pl.DataFrame, bank_id: int | None,
                    entity_vocab: list[str] | None = None) -> pl.DataFrame:
    """accounts.csv 의 법인 유형(entity_type)과 은행 국가. 환경 B 에서는 자행 고객 정보만 알 수 있으므로
    타행 계좌의 entity_type 은 미상(-1) 처리한다. 은행 국가는 송금 메시지로 알 수 있다고 가정.
    entity_vocab: 학습 데이터셋(HI)의 유형 목록. 주면 그 순서로 코드화(독립 평가셋에서 코드 밀림 방지)."""
    vocab = entity_vocab if entity_vocab is not None else sorted(nodes["entity_type"].drop_nulls().unique().to_list())
    et_vocab = {v: i for i, v in enumerate(vocab)}
    nd = nodes.select(
        "node", pl.col("bank_id").alias("nb"),
        pl.col("entity_type").replace_strict(et_vocab, default=-1, return_dtype=pl.Int16).alias("et"),
    )
    out = base.select(["tx_id", "src", "dst"])
    for who in ("src", "dst"):
        out = out.join(nd.rename({"node": who, "nb": f"{who}_nb", "et": f"{who}_entity_type"}), on=who,
                       how="left", maintain_order="left")
        if bank_id is not None:
            out = out.with_columns(pl.when(pl.col(f"{who}_nb") == bank_id).then(pl.col(f"{who}_entity_type"))
                                   .otherwise(-1).alias(f"{who}_entity_type"))
    f = out.select("tx_id", "src_entity_type", "dst_entity_type")
    if bank_id is not None:
        f = f.join(base.select("tx_id",
                               pl.when((pl.col("from_bank_id") == bank_id) & (pl.col("to_bank_id") == bank_id)).then(0)
                               .when(pl.col("from_bank_id") == bank_id).then(1).otherwise(2).cast(pl.Int8)
                               .alias("direction_wrt_bank")),  # 0 내부, 1 당행→타행, 2 타행→당행
                   on="tx_id", maintain_order="left")
    return f


def build_features(base: pl.DataFrame, nodes: pl.DataFrame, out_dir: Path, bank_id: int | None = None,
                   log=print) -> dict[str, Path]:
    """base 는 해당 환경에서 관측 가능한 거래만 포함해야 한다(환경 B 는 restrict_to_bank 적용 후 전달)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = base.sort("tx_id")
    files = {g: out_dir / f"f_{g}.parquet" for g in ["tx", "src", "dst", "pair", "snap", "static"]}
    files["labels"] = out_dir / "labels.parquet"
    done = lambda g: _valid(files[g])  # noqa: E731  (재실행 시 완료된 그룹은 건너뜀)
    tf = None
    if not done("tx") or not (done("src") and done("dst")):
        tf = transaction_features(base)
        if not done("tx"):
            _write(tf, files["tx"])
    h = base.select("tx_id", "t", "src", "dst", pl.col("amount_paid_usd").alias("amt"))
    if not (done("src") and done("dst")):
        tabs = _tables(h.with_columns(pl.col("amt").fill_null(0.0)))
        for who in ("src", "dst"):
            if done(who):
                continue
            f = compute_account_features(h, who, tabs)
            role = "out" if who == "src" else "in"
            # 현재 금액(log) - 과거 평균 금액(log): 과거 대비 금액 변화. 이력 없으면 null
            f = f.with_columns(
                pl.when(pl.col(f"{who}_{role}_cnt") > 0)
                .then(tf["log_amt_paid_usd"] - (pl.col(f"{who}_{role}_amt_mean") + 1).log())
                .cast(pl.Float32).alias(f"amt_vs_{who}_{role}_mean_log"))
            _write(f, files[who])
            log(f"  {who} features: {f.width - 1} cols")
            del f; gc.collect()
        del tabs
    del tf; gc.collect()
    if not done("pair"):
        _write(compute_pair_features(h), files["pair"])
    del h; gc.collect()
    if not done("snap"):
        _write(compute_snapshot_features(base.select("tx_id", "day", "src", "dst"), nodes.height).sort("tx_id"),
               files["snap"])
        gc.collect()
    if not done("static"):
        _write(static_features(base, nodes, bank_id), files["static"])
    if not _valid(files["labels"]):
        _write(base.select("tx_id", "split", "day", "t", "is_laundering", "src", "dst", "from_bank_id", "to_bank_id"),
               files["labels"])
    return files


def _valid(fp: Path) -> bool:
    if not fp.exists():
        return False
    try:
        import pyarrow.parquet as pq

        pq.ParquetFile(fp).metadata
        return True
    except Exception:
        return False


def _write(df: pl.DataFrame, fp: Path) -> None:
    """원자적 저장: 임시 파일에 쓴 뒤 교체(디스크 부족 등으로 중단 시 손상 파일이 남지 않도록)."""
    tmp = fp.with_suffix(".tmp")
    df.write_parquet(tmp)
    tmp.replace(fp)


FEATURE_GROUPS = ["tx", "src", "dst", "pair", "snap", "static"]


def load_features(out_dir: Path, groups=FEATURE_GROUPS, splits=None, columns: list[str] | None = None) -> pl.DataFrame:
    """labels + 지정 그룹 특성을 tx_id 로 결합. splits 로 구간 필터."""
    df = pl.scan_parquet(out_dir / "labels.parquet")
    for g in groups:
        df = df.join(pl.scan_parquet(out_dir / f"f_{g}.parquet"), on="tx_id", how="left", maintain_order="left")
    if splits is not None:
        df = df.filter(pl.col("split").cast(pl.String).is_in(list(splits)))
    if columns is not None:
        df = df.select(columns)
    return df.collect()


def feature_columns(df: pl.DataFrame, groups_exclude_graph: bool = False) -> list[str]:
    cols = [c for c in df.columns if c not in LABEL_AND_META]
    if groups_exclude_graph:
        cols = [c for c in cols if not is_graph_feature(c)]
    return cols


def is_graph_feature(c: str) -> bool:
    """'그래프 특성' 그룹: 고유 거래상대 수(차수), 반복/역방향 쌍, 스냅샷 구조 특성."""
    return c.startswith("snap_") or c.startswith("pair_") or c.endswith("_uniq")
