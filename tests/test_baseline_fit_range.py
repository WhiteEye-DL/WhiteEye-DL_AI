"""정형 기준선(run_baseline) 스케일러 · 범주 목록 적합 범위 회귀 테스트 (합성 소규모 환경).

DATA_SPEC §7 누수 방지 2번: 정규화 통계 · 범주 사전은 학습일 9/2~5(day 1~4)에서만 구한다.
- 9/1(day 0, 이력 전용)과 9/6(day 5, 내부 검증)은 적합에 쓰지 않는다.
- 음성 표본화(train_neg_rate < 1)로 고른 학습 행이 아니라, 적합 날짜의 표본화 전 전체 행으로 구한다.
- common_v1(학습 9/2~5, 음성 전체)은 수정 전과 결과가 같아야 한다(공유 수치 재현).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from whiteeye.features.scaling import TrainOnlyScaler

ROOT = Path(__file__).resolve().parents[1]
DAYS_TRAIN, DAYS_VAL, PER_DAY = 6, 2, 300          # train split = day 0~5(9/1~6), val = day 6~7
BCFG = {"common": {"seed": 42, "env": "A", "train_neg_rate": 0.2, "holdout_neg_rate": 0.2},
        "split_profiles": {
            "common_v1": {"train_days": [1, 4], "holdout_days": [5, 5], "train_neg_rate": 1.0, "holdout_neg_rate": 1.0},
            "days_only": {"train_days": [1, 4], "holdout_days": [5, 5], "train_neg_rate": 0.2, "holdout_neg_rate": 0.2},
            "neg_only": {"train_days": [0, 3], "holdout_days": [4, 5], "train_neg_rate": 1.0, "holdout_neg_rate": 1.0}}}
DCFG = {"split": {"train_internal_holdout_days": 2}}


def _load_run_baseline():
    spec = importlib.util.spec_from_file_location("run_baseline_under_test", ROOT / "scripts" / "run_baseline.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


RB = _load_run_baseline()


def _env(tmp_path: Path, name: str, mutate_day0: bool = False) -> Path:
    """labels + f_tx 한 묶음짜리 환경. mutate_day0=True 면 9/1(day 0) 행의 특성값만 크게 바꾸고 새 범주를 넣는다."""
    rng = np.random.default_rng(7)
    n_days = DAYS_TRAIN + DAYS_VAL
    n = n_days * PER_DAY
    day = np.repeat(np.arange(n_days), PER_DAY)
    tx_id = np.arange(n, dtype=np.int64)
    y = (rng.random(n) < 0.05).astype(np.int8)
    amt = rng.normal(5 + day * 0.3, 1.0, n).astype(np.float32)          # 날짜마다 분포가 달라 적합 범위가 결과에 드러남
    fmt = rng.integers(0, 4, n).astype(np.float32)
    cnt = rng.poisson(2 + day, n).astype(np.float32)
    cnt[rng.random(n) < 0.05] = np.nan
    if mutate_day0:
        d0 = day == 0
        amt[d0] *= 1000
        cnt[d0] = 1e6
        fmt[d0] = 99                                                     # 9/1 에만 있는 범주
    env = tmp_path / name / "env_A"
    env.mkdir(parents=True)
    split = np.where(day < DAYS_TRAIN, "train", "val")
    pl.DataFrame({"tx_id": tx_id, "day": day.astype(np.int16), "t": (day * 1440).astype(np.int32),
                  "is_laundering": y, "split": split}).write_parquet(env / "labels.parquet")
    pl.DataFrame({"tx_id": tx_id, "log_amt_usd": amt, "payment_format_code": fmt, "src_out_cnt_24h": cnt}) \
        .write_parquet(env / "f_tx.parquet")
    work = tmp_path / name / "work"
    work.mkdir()
    va = split == "val"
    pl.DataFrame({"tx_id": tx_id[va], "day": day[va], "is_laundering": y[va]}).write_parquet(work / "eval_val.parquet")
    pl.DataFrame({"tx_id": tx_id.astype(np.uint32), "group_size": np.ones(n), "group_id": np.full(n, -1.0)}) \
        .write_parquet(work / "tx_groups.parquet")
    return tmp_path / name


def _data(monkeypatch, base: Path, profile: str | None):
    monkeypatch.setattr(RB, "env_dir", lambda env, cfg=None: base / "env_A")
    monkeypatch.setattr(RB, "work_dir", lambda cfg=None: base / "work")
    prof = None if profile is None else {"name": profile, **BCFG["split_profiles"][profile]}
    return RB.Data(DCFG, BCFG, prof)


def _fit_day_rows(base: Path, lo: int, hi: int) -> np.ndarray:
    df = pl.read_parquet(base / "env_A" / "labels.parquet").join(pl.read_parquet(base / "env_A" / "f_tx.parquet"), on="tx_id")
    df = df.filter(pl.col("day").is_between(lo, hi))
    return df.select(["log_amt_usd", "payment_format_code", "src_out_cnt_24h"]).to_numpy().astype(np.float32)


@pytest.mark.parametrize("profile", [None, "neg_only"])
def test_history_day_does_not_change_scaler(tmp_path, monkeypatch, profile):
    """예비 실험 방식(학습 9/1~4)도 스케일러 · 범주 목록은 9/1 값을 쓰지 않는다."""
    a = _data(monkeypatch, _env(tmp_path, "a"), profile)
    b = _data(monkeypatch, _env(tmp_path, "b", mutate_day0=True), profile)
    np.testing.assert_array_equal(a.scaled("relhist")[2], b.scaled("relhist")[2])
    assert a.catmiss("relhist")[3] == b.catmiss("relhist")[3]
    assert "payment_format_code=99" not in b.catmiss("relhist")[3]
    assert a.split_info["scaler_fit_days"] == [1, 3]


def test_scaler_ignores_negative_sampling(tmp_path, monkeypatch):
    """days_only(음성 0.2)도 정규화 통계는 9/2~5 표본화 전 전체 행에서 구한다."""
    base = _env(tmp_path, "a")
    d = _data(monkeypatch, base, "days_only")
    assert len(d.ytr) < 4 * PER_DAY                                     # 학습 행은 표본화됨
    ref = TrainOnlyScaler().fit(_fit_day_rows(base, 1, 4))
    np.testing.assert_allclose(d.scaled("relhist")[2], ref.transform(d.Xva), rtol=0, atol=1e-6)
    assert d.split_info["scaler_fit_days"] == [1, 4]
    assert d.split_info["n_scaler_fit"] == 4 * PER_DAY


def test_common_v1_unchanged(tmp_path, monkeypatch):
    """공통 조건 common_v1 은 학습 행 = 적합 행이라 수정 전(학습 행으로 적합)과 값이 같다."""
    d = _data(monkeypatch, _env(tmp_path, "a"), "common_v1")
    Xtr, _, Xva, _ = d.view("relhist")
    old = TrainOnlyScaler().fit(Xtr)
    np.testing.assert_array_equal(d.scaled("relhist")[0], old.transform(Xtr))
    np.testing.assert_array_equal(d.scaled("relhist")[2], old.transform(Xva))
    assert d.split_info["scaler_fit_days"] == [1, 4]


def test_subset_columns_match_direct_fit(tmp_path, monkeypatch):
    """특성 묶음별 스케일러(열 일부)는 그 열만으로 직접 적합한 것과 같다."""
    base = _env(tmp_path, "a")
    d = _data(monkeypatch, base, "days_only")
    Xb_tr, _, Xb_va, cols = d.view("basic")
    idx = [d.cols.index(c) for c in cols]
    ref = TrainOnlyScaler().fit(_fit_day_rows(base, 1, 4)[:, idx])
    np.testing.assert_allclose(d.scaled("basic")[2], ref.transform(Xb_va), rtol=0, atol=1e-6)


def test_fit_rows_rules():
    from whiteeye.baselines.fit_range import scaler_fit_rows

    day = np.repeat(np.arange(6), 3)
    train = (day >= 0) & (day <= 3)
    assert sorted(set(day[scaler_fit_rows(day, train)])) == [1, 2, 3]
    with pytest.raises(ValueError):
        scaler_fit_rows(day, day == 0)                                  # 9/1 만 학습하면 적합할 날짜가 없음
