"""은행 시야 임시 데이터(wk1212_070A · wk1212_012A) 읽기 · 전처리. 은행은 manifest 의 bank_id 로 정한다.

입력 폴더: features.parquet · labels.parquet · edges.parquet · feature_groups.json · manifest.json
- 라벨은 day 1~5 만 메모리에 올린다. 평가일(day 6~7) 라벨은 학습 코드가 아예 갖지 않는다(y = -1).
- day 8 이후 행은 읽자마자 버린다(Test 미사용).
- 변환 통계(부호 보존 log1p · 표준화 · 결측 중앙값 · 범주 목록)는 day 1~4 에서만 적합(FitStats 재사용).
- 계좌 · 은행 · 거래 ID 처럼 보이는 특성 이름이 있으면 멈춘다.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from ..bank_view import RECORDED_POSITIVES, check_bank_id
from ..baselines.fit_range import FitStats, scaler_fit_rows
from ..features.leakage import check_feature_names

TRAIN_DAYS, INNER_DAY, EVAL_DAYS, LAST_DAY = (1, 2, 3, 4), 5, (6, 7), 7
# 거래 정보만 → +이력 → +이력+관계
FEATURE_SETS = {"tx": ("tx",), "tx_hist": ("tx", "history"), "tx_hist_rel": ("tx", "history", "relation")}
GROUP_ALIASES = {"tx": ("tx", "basic", "transaction"), "history": ("history", "hist"),
                 "relation": ("relation", "rel", "graph")}
# 식별자로 볼 수 있는 이름(특성으로 쓰면 안 됨)
_ID_RE = re.compile(r"(^|_)(acct|account|node|key|iban|id|idx|tx_id)$|^(src|dst|from|to)(_(bank|account|acct|node|key|id))*$")
NEVER = {"tx_id", "day", "t", "split", "is_laundering", "label", "y", "timestamp"}


def check_no_ids(cols) -> None:
    bad = [c for c in cols if c in NEVER or _ID_RE.search(c)]
    bad += [c for c in check_feature_names(list(cols)) if c not in bad]
    if bad:
        raise ValueError(f"모델 입력에 식별자 · 라벨성 열: {bad}")


@dataclass
class Bank070:
    tx_id: np.ndarray
    day: np.ndarray
    y: np.ndarray                 # day 1~5 만 0/1, 나머지 -1
    X: np.ndarray                 # 원값 float32 (n, len(cols))
    cols: list
    groups: dict                  # tx · history · relation → 열 이름
    cat_cols: list
    src: np.ndarray
    dst: np.ndarray
    bank: str
    data_version: str
    manifest: dict = field(default_factory=dict)
    _fit: FitStats | None = None
    _cache: dict = field(default_factory=dict)

    def feature_names(self, fs: str) -> list:
        return [c for g in FEATURE_SETS[fs] for c in self.groups[g]]

    @property
    def fit(self) -> FitStats:
        if self._fit is None:
            rows = scaler_fit_rows(self.day, np.isin(self.day, TRAIN_DAYS))
            self._fit = FitStats.fit(self.X[rows], self.cols, self.cat_cols, self.day[rows])
        return self._fit

    def matrix(self, fs: str) -> tuple[np.ndarray, list]:
        """표준화 수치 + 범주 one-hot(day 1~4 에 나온 값만) + 결측 표시. run_baseline 의 catmiss 입력과 같은 방식."""
        if fs in self._cache:
            return self._cache[fs]
        names = self.feature_names(fs)
        check_no_ids(names)
        num = [c for c in names if c not in self.cat_cols]
        cats = [c for c in names if c in self.cat_cols]
        ix = {c: j for j, c in enumerate(self.cols)}
        ni = [ix[c] for c in num]
        raw = self.X[:, ni]
        parts = [self.fit.scaler_for(ni).transform(raw)] if num else []
        out = list(num)
        for c in cats:
            v = self.fit.vocab[c]
            parts.append((self.X[:, ix[c]][:, None] == v[None, :]).astype(np.float32))
            out += [f"{c}={x:g}" for x in v]
        miss = [k for k, c in enumerate(num) if self.fit.has_nan[c]]
        if miss:
            parts.append(np.isnan(raw[:, miss]).astype(np.float32))
            out += [f"{num[k]}_isna" for k in miss]
        M = np.ascontiguousarray(np.concatenate(parts, 1), dtype=np.float32)
        if not np.isfinite(M).all():
            raise ValueError(f"{fs}: 변환 뒤 NaN/inf")
        self._cache[fs] = (M, out)
        return self._cache[fs]


def _groups(d: Path, feat_cols: list) -> tuple[dict, list]:
    """feature_groups.json(basic · hist · rel · mask, 서로 겹치지 않음) → tx · history · relation.
    mask(관측 여부 표시)는 '전날까지 본 계좌인가'라는 이력 정보라 history 에 붙인다."""
    raw = json.loads((d / "feature_groups.json").read_text("utf-8"))
    out = {}
    for k, al in GROUP_ALIASES.items():
        hit = [a for a in al if a in raw]
        if len(hit) != 1:
            raise ValueError(f"feature_groups.json 에 {k} 묶음이 없거나 여럿: {list(raw)}")
        out[k] = list(raw[hit[0]])
    out["history"] += list(raw.get("mask", []))
    allc = [c for v in out.values() for c in v]
    if len(allc) != len(set(allc)):
        raise ValueError("특성이 두 묶음에 겹침(묶음은 서로 겹치지 않아야 함)")
    miss = [c for c in allc if c not in feat_cols]
    if miss:
        raise ValueError(f"features.parquet 에 없는 특성: {miss}")
    cats = raw.get("categorical") or [c for c in allc if c.endswith("_code")]
    return out, [c for c in cats if c in allc]


def load_bank070(data_dir: str | Path, check_counts: bool = True) -> Bank070:
    d = Path(data_dir)
    man = json.loads((d / "manifest.json").read_text("utf-8"))
    fc = list(pl.read_parquet_schema(d / "features.parquet"))
    groups, cats = _groups(d, fc)
    cols = [c for v in groups.values() for c in v]
    check_no_ids(cols)
    key = pl.col("tx_id").cast(pl.Int64)
    e = (pl.scan_parquet(d / "edges.parquet").with_columns(key).filter(pl.col("day") <= LAST_DAY)
         .select("tx_id", pl.col("day").cast(pl.Int64), "src", "dst").sort("tx_id").collect())
    tid = e["tx_id"]
    if tid.is_duplicated().any():
        raise ValueError("edges.parquet tx_id 중복")
    f = (pl.scan_parquet(d / "features.parquet").with_columns(key).select("tx_id", *[pl.col(c).cast(pl.Float32) for c in cols])
         .filter(pl.col("tx_id").is_in(tid.implode())).sort("tx_id").collect())
    # 이력용 day 0 행이 features 에 없을 수 있다 → edges 기준으로 맞추고 빈 행은 NaN. day 1~7 은 반드시 있어야 한다.
    if f["tx_id"].is_duplicated().any():
        raise ValueError("features.parquet tx_id 중복")
    if not f["tx_id"].equals(tid):
        f = e.select("tx_id").join(f.with_columns(pl.lit(True).alias("__has")), on="tx_id", how="left", maintain_order="left")
        lost = int((f["__has"].is_null() & (e["day"] >= 1)).sum())
        if lost:
            raise ValueError(f"day 1~7 거래 {lost}건의 특성이 없음")
        f = f.drop("__has")
    X = np.empty((f.height, len(cols)), np.float32)
    for j, c in enumerate(cols):
        X[:, j] = f[c].to_numpy()
    X[~np.isfinite(X)] = np.nan
    del f
    day = e["day"].to_numpy().copy()
    lab = (pl.scan_parquet(d / "labels.parquet").with_columns(key).select("tx_id", pl.col("is_laundering").cast(pl.Int8))
           .join(e.lazy().filter(pl.col("day").is_between(1, INNER_DAY)).select("tx_id"), on="tx_id", how="semi").collect())
    yj = e.select("tx_id").join(lab, on="tx_id", how="left", maintain_order="left")["is_laundering"]
    y = yj.fill_null(-1).to_numpy().copy()
    if (y[(day >= 1) & (day <= INNER_DAY)] < 0).any():
        raise ValueError("day 1~5 라벨 누락")
    bank = check_bank_id(man["bank_id"])
    if check_counts and bank in RECORDED_POSITIVES:      # 기록된 학습 · 내부 검증 양성 수와 다르면 멈춘다
        got = {"train": int((y[np.isin(day, TRAIN_DAYS)] == 1).sum()), "inner_val": int((y[day == INNER_DAY] == 1).sum())}
        want = {k: RECORDED_POSITIVES[bank][k] for k in got}
        if got != want:
            raise ValueError(f"{bank} 양성 수 {got} ≠ 기록 {want}")
    return Bank070(tid.to_numpy().copy(), day, y, X, cols, groups, cats, e["src"].to_numpy().copy(), e["dst"].to_numpy().copy(),
                   bank, str(man["data_version"]), man)
