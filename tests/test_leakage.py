"""미래 정보 누수 방지 자동 테스트 (합성 소규모 데이터로 빠르게 실행).

실행: python -m pytest -q tests
"""
from __future__ import annotations


import numpy as np
import polars as pl
import pytest

from whiteeye.data.split import find_day_split, split_labels  # noqa: E402
from whiteeye.features.build import FEATURE_GROUPS, build_features, feature_columns, load_features, restrict_to_bank  # noqa: E402
from whiteeye.features.fx import estimate_usd_rates  # noqa: E402
from whiteeye.features.history import compute_history_features  # noqa: E402
from whiteeye.features.scaling import TrainOnlyScaler  # noqa: E402
from whiteeye.graph.snapshot import compute_snapshot_features  # noqa: E402


def synth_tx(n=600, n_acc=40, n_days=6, seed=0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.sort(rng.integers(0, n_days * 1440, n))
    t[10:20] = t[10]  # 같은 분 거래 다수(동시각 처리 검증)
    return pl.DataFrame({
        "tx_id": np.arange(n), "t": t.astype(np.int32), "day": (t // 1440).astype(np.int16),
        "src": rng.integers(0, n_acc, n).astype(np.int32), "dst": rng.integers(0, n_acc, n).astype(np.int32),
        "amt": rng.lognormal(5, 2, n),
    })


def _assert_same(a: pl.DataFrame, b: pl.DataFrame):
    a, b = a.sort("tx_id"), b.sort("tx_id")
    assert a.columns == b.columns
    for c in a.columns:
        x, y = a[c].to_numpy().astype(float), b[c].to_numpy().astype(float)
        assert np.allclose(np.nan_to_num(x, nan=-7.7), np.nan_to_num(y, nan=-7.7), rtol=1e-5), c


@pytest.mark.parametrize("cut_day", [1, 3, 5])
def test_history_features_ignore_future_truncation(cut_day):
    """cut 이후 거래를 삭제해도 cut 이전 거래의 특성은 변하지 않아야 한다."""
    tx = synth_tx()
    cut = cut_day * 1440
    full = compute_history_features(tx).filter(pl.col("tx_id").is_in(tx.filter(pl.col("t") < cut)["tx_id"].implode()))
    trunc = compute_history_features(tx.filter(pl.col("t") < cut))
    _assert_same(full, trunc)


def test_history_features_ignore_future_perturbation():
    """미래 거래의 계좌·금액을 바꿔도 과거 거래 특성은 동일해야 한다."""
    tx = synth_tx()
    cut = 3 * 1440
    rng = np.random.default_rng(1)
    fut = pl.col("t") >= cut
    tx2 = tx.with_columns(
        pl.when(fut).then(pl.Series(rng.integers(0, 40, tx.height)).cast(pl.Int32)).otherwise(pl.col("src")).alias("src"),
        pl.when(fut).then(pl.col("amt") * 1000).otherwise(pl.col("amt")).alias("amt"))
    n_past = tx.filter(~fut).height  # t 정렬 → tx_id < n_past 가 과거 거래
    a = compute_history_features(tx).filter(pl.col("tx_id") < n_past)
    b = compute_history_features(tx2).filter(pl.col("tx_id") < n_past)
    _assert_same(a, b)


def test_same_minute_transactions_excluded():
    """같은 분에 발생한 거래는 서로의 이력에 포함되지 않는다(보수적 규칙)."""
    tx = pl.DataFrame({"tx_id": [0, 1, 2], "t": [100, 100, 101], "src": [1, 1, 1], "dst": [2, 3, 4], "amt": [1.0, 2.0, 3.0]})
    f = compute_history_features(tx)
    assert f["src_out_cnt"].to_list() == [0, 0, 2]
    assert f["src_out_uniq"].to_list() == [0, 0, 2]
    assert f["src_is_new"].to_list() == [1, 1, 0]


def test_snapshot_features_use_only_previous_days():
    tx = synth_tx()
    n = 40
    full = compute_snapshot_features(tx.select("tx_id", "day", "src", "dst"), n)
    for d in [1, 3, 5]:
        sub = tx.filter(pl.col("day") <= d)  # d 일 이후를 제거
        part = compute_snapshot_features(sub.select("tx_id", "day", "src", "dst"), n)
        ids = tx.filter(pl.col("day") == d)["tx_id"].implode()
        _assert_same(full.filter(pl.col("tx_id").is_in(ids)), part.filter(pl.col("tx_id").is_in(ids)))
    # 같은 날의 다른 거래를 제거해도 남은 거래의 특성은 불변(당일 거래 미포함)
    d = 2
    keep = tx.filter(pl.col("day") == d)["tx_id"].head(5)
    tx2 = tx.filter((pl.col("day") != d) | pl.col("tx_id").is_in(keep.implode()))
    a = compute_snapshot_features(tx.select("tx_id", "day", "src", "dst"), n).filter(pl.col("tx_id").is_in(keep.implode()))
    b = compute_snapshot_features(tx2.select("tx_id", "day", "src", "dst"), n).filter(pl.col("tx_id").is_in(keep.implode()))
    _assert_same(a, b)


def test_temporal_split_is_ordered_and_disjoint():
    counts = [100, 80, 30, 30, 70, 70, 70, 70, 90, 30, 1, 1]
    i, j, _ = find_day_split(counts[:10], (0.6, 0.2, 0.2))
    day = np.repeat(np.arange(len(counts)), counts)
    lab = split_labels(day, i, j, last_day=9)
    tr, va, te, tail = (day[lab == s] for s in ["train", "val", "test", "tail"])
    assert tr.max() < va.min() and va.max() < te.min() and te.max() < tail.min()
    assert len(tr) + len(va) + len(te) + len(tail) == len(day)


def _synth_base(seed=0) -> tuple[pl.DataFrame, pl.DataFrame]:
    tx = synth_tx(seed=seed)
    rng = np.random.default_rng(seed)
    bank_of = rng.integers(1, 5, 40)
    i, j, _ = find_day_split(tx.group_by("day").len().sort("day")["len"].to_numpy(), (0.6, 0.2, 0.2))
    base = tx.with_columns(
        pl.Series("split", split_labels(tx["day"].to_numpy(), i, j, None)).cast(pl.Categorical),
        pl.Series("from_bank_id", bank_of[tx["src"].to_numpy()]).cast(pl.Int32),
        pl.Series("to_bank_id", bank_of[tx["dst"].to_numpy()]).cast(pl.Int32),
        pl.col("amt").alias("amount_paid_usd"), pl.col("amt").alias("amount_received_usd"), pl.col("amt").alias("amount_paid"),
        pl.lit("US Dollar").alias("payment_currency"), pl.lit("US Dollar").alias("receiving_currency"),
        pl.lit(0, dtype=pl.Int16).alias("payment_format_code"), pl.lit(0, dtype=pl.Int16).alias("payment_currency_code"),
        pl.lit(0, dtype=pl.Int16).alias("receiving_currency_code"),
        (pl.Series(rng.random(tx.height)) < 0.05).cast(pl.Int8).alias("is_laundering"),
        (pl.datetime(2022, 9, 1) + pl.duration(minutes=pl.col("t"))).alias("timestamp"),
    )
    nodes = pl.DataFrame({"node": np.arange(40, dtype=np.int32), "bank_id": bank_of.astype(np.int64),
                          "entity_type": rng.choice(["Corporation", "Partnership"], 40)})
    return base, nodes


def test_restricted_env_ignores_unobserved_transactions(tmp_path):
    """환경 B: 해당 은행이 참여하지 않은 타행 간 거래를 바꿔도 특성이 동일해야 한다."""
    base, nodes = _synth_base()
    bank = 2
    unobs = (pl.col("from_bank_id") != bank) & (pl.col("to_bank_id") != bank)
    base2 = base.with_columns(pl.when(unobs).then(pl.col("amount_paid_usd") * 50).otherwise(pl.col("amount_paid_usd"))
                              .alias("amount_paid_usd"),
                              pl.when(unobs).then((pl.col("t") - 3).clip(0)).otherwise(pl.col("t")).alias("t"))
    build_features(restrict_to_bank(base, bank), nodes, tmp_path / "a", bank_id=bank, log=lambda *_: None)
    build_features(restrict_to_bank(base2, bank), nodes, tmp_path / "b", bank_id=bank, log=lambda *_: None)
    fa = load_features(tmp_path / "a").drop("split")
    fb = load_features(tmp_path / "b").drop("split")
    _assert_same(fa, fb)
    # 타행 고객의 entity_type 은 미상(-1)
    f = load_features(tmp_path / "a")
    assert (f.filter(pl.col("from_bank_id") != bank)["src_entity_type"] == -1).all()


def test_no_label_or_event_columns_in_features(tmp_path):
    base, nodes = _synth_base()
    build_features(base, nodes, tmp_path / "A", log=lambda *_: None)
    df = load_features(tmp_path / "A", FEATURE_GROUPS)
    cols = feature_columns(df)
    banned = ("is_laundering", "pattern", "split", "label")
    assert not [c for c in cols if any(b in c for b in banned)]
    assert "tx_id" not in cols and "t" not in cols and "day" not in cols


def test_scaler_fit_uses_train_only():
    rng = np.random.default_rng(0)
    Xtr, Xte = rng.normal(size=(100, 3)), rng.normal(size=(50, 3))
    s1 = TrainOnlyScaler().fit(Xtr)
    s2 = TrainOnlyScaler().fit(Xtr)
    Xte_changed = Xte * 1e6
    _ = s2.transform(Xte_changed)
    assert np.allclose(s1.mean_, s2.mean_) and np.allclose(s1.std_, s2.std_)


def test_fx_rates_from_train_unchanged_by_val_test():
    base = pl.DataFrame({
        "payment_currency": ["Euro", "US Dollar", "Yen", "Euro"], "receiving_currency": ["US Dollar", "Yen", "US Dollar", "Yen"],
        "amount_paid": [100.0, 10.0, 1000.0, 100.0], "amount_received": [110.0, 1400.0, 7.1, 15400.0],
        "split": ["train", "train", "train", "test"]})
    r1 = estimate_usd_rates(base.filter(pl.col("split") == "train"))
    base2 = base.with_columns(pl.when(pl.col("split") == "test").then(1e9).otherwise(pl.col("amount_received")).alias("amount_received"))
    r2 = estimate_usd_rates(base2.filter(pl.col("split") == "train"))
    assert np.allclose(r1["usd_per_unit"].to_numpy(), r2["usd_per_unit"].to_numpy())


def test_features_invariant_to_label_permutation(tmp_path):
    """라벨을 섞어도 특성 파일은 한 글자도 바뀌지 않아야 한다(라벨이 특성에 들어가지 않음)."""
    base, nodes = _synth_base()
    rng = np.random.default_rng(3)
    base2 = base.with_columns(pl.Series("is_laundering", rng.permutation(base["is_laundering"].to_numpy())))
    build_features(base, nodes, tmp_path / "a", log=lambda *_: None)
    build_features(base2, nodes, tmp_path / "b", log=lambda *_: None)
    for g in FEATURE_GROUPS:
        _assert_same(pl.read_parquet(tmp_path / "a" / f"f_{g}.parquet"), pl.read_parquet(tmp_path / "b" / f"f_{g}.parquet"))


def test_leakage_name_guard():
    from whiteeye.features.leakage import check_feature_names
    assert check_feature_names(["log_amt_paid_usd", "src_out_cnt"]) == []
    bad = check_feature_names(["is_laundering", "group_size", "pattern_type", "split", "y_true", "label_mask"])
    assert len(bad) == 6
