import datetime as dt

import numpy as np
import polars as pl
import pytest

from whiteeye import bank_view as bv
from whiteeye.baselines import bank070 as T


def _frame(seed=0, n=6000, ties=True):
    r = np.random.default_rng(seed)
    day = r.integers(6, 8, n)
    y = (r.random(n) < 0.01).astype(np.int8)
    s = r.normal(size=n) + y
    if ties:
        s = np.round(s, 1)
    cand = pl.DataFrame({"tx_id": np.arange(n, dtype=np.int64), "day": day.astype(np.int32), "is_laundering": y})
    return cand, s


@pytest.mark.parametrize("ties", [True, False])
def test_boot_metric_matches_evaluator(ties):
    cand, s = _frame(ties=ties)
    rows = bv.evaluate_bank(cand, pl.DataFrame({"tx_id": cand["tx_id"], "score": s}), bank="070", scenario="A",
                            model_id="m", run_id="r", ks=(50,))
    a = [r for r in rows if r["day"] == "all"][0]
    b = T.BootMetric(cand["is_laundering"].to_numpy(), s, cand["day"].to_numpy(), cand["tx_id"].to_numpy(), k=50)
    w = np.ones(len(s), np.uint8)
    assert b.ap(w) == pytest.approx(a["ap"], abs=1e-12)
    assert b.hits(w) == a["n_tp"]


def test_boot_metric_equals_duplicated_rows():
    cand, s = _frame(1, 1500, ties=False)
    y, day = cand["is_laundering"].to_numpy(), cand["day"].to_numpy()
    w = T.day_bootstrap_weights(day, 1, 3)[0]
    i = np.repeat(np.arange(len(s)), w)
    dup = T.BootMetric(y[i], s[i], day[i], np.arange(len(i)), k=50)
    b = T.BootMetric(y, s, day, np.arange(len(s)), k=50)
    one = np.ones(len(i), np.uint8)
    assert b.ap(w) == pytest.approx(dup.ap(one)) and b.hits(w) == dup.hits(one)
    for d in (6, 7):
        assert w[day == d].sum() == (day == d).sum()      # 날짜별 추출 수 고정


def test_permute_keeps_daily_counts():
    day = np.repeat([1, 2, 3], 100)
    y = np.zeros(300, np.int8)
    y[:5] = 1; y[150:153] = 1
    p = T.permute_labels(y, day, 0)
    assert [p[day == d].sum() for d in (1, 2, 3)] == [5, 3, 0] and (p != y).any()


def test_rate_table_and_unseen():
    k, y = np.array([0, 0, 1, 1]), np.array([1, 0, 0, 0])
    np.testing.assert_allclose(T.rate_table(k, y, np.array([0, 1, 9, -1])), [0.5, 0, 0.25, 0.25])


def test_random_reference():
    d = T.random_hits_dist([(1000, 10), (2000, 20)], 100)
    assert d.sum() == pytest.approx(1) and (d * np.arange(len(d))).sum() == pytest.approx(2.0)
    assert T.random_ap_sims(2000, 20, 300).mean() == pytest.approx(0.0135, abs=0.004)


def test_expected_hits_random_ties():
    y, s, day = np.array([1, 0, 0, 0]), np.array([2, 2, 1, 1]), np.zeros(4)
    assert T.expected_hits_random_ties(y, s, day, 1) == 0.5
    assert T.expected_hits_random_ties(y, s, day, 3) == 1.0


def test_column_sets_are_nested_and_src_cols():
    g = {"basic": ["hour", "src_entity_type"], "hist": ["src_out_cnt", "dst_in_cnt", "amt_vs_src_out_mean_log"],
         "rel": ["snap_src_in_deg", "pair_cnt"], "mask": ["src_full_view"]}
    s = T.column_sets(g)
    assert set(s["basic"]) < set(s["hist"]) < set(s["rel"])
    assert T.src_identity_cols(s["rel"]) == ["src_entity_type", "src_out_cnt", "amt_vs_src_out_mean_log",
                                             "snap_src_in_deg", "src_full_view"]


def test_early_stopping_uses_ap_only():
    r = np.random.default_rng(0)
    X = r.normal(size=(8000, 4))
    y = (r.random(8000) < 1 / (1 + np.exp(4 - 1.5 * X[:, 0]))).astype(int)
    kw = {"params": {"n_estimators": 60, "early_stopping_rounds": 20}}
    a = T.train_lgbm(X[:6000], y[:6000], X[6000:], y[6000:], 42, **kw)
    b = T.train_lgbm(X[:6000], y[:6000], X[6000:], y[6000:], 42, repo_stop=True, **kw)
    assert list(a.evals_result_["valid_0"]) == ["average_precision"]
    assert set(b.evals_result_["valid_0"]) == {"average_precision", "binary_logloss"}


def test_b1_feature_matches_bruteforce_and_future_cut():
    from whiteeye.features.b1 import b1_unique_senders_24h
    r = np.random.default_rng(5)
    n = 800
    tx = pl.DataFrame({"tx_id": np.arange(n, dtype=np.int64), "t": np.sort(r.integers(0, 4000, n)).astype(np.int32),
                       "src": r.integers(0, 12, n).astype(np.int32), "dst": r.integers(0, 8, n).astype(np.int32)})
    tgt = tx.filter(pl.col("tx_id") % 3 == 0)
    got = b1_unique_senders_24h(tx, tgt)
    assert got["tx_id"].to_list() == tgt["tx_id"].to_list()
    S, D, TT = tx["src"].to_numpy(), tx["dst"].to_numpy(), tx["t"].to_numpy()
    want = [len(set(S[(D == d) & (TT < t) & (TT >= t - 1440)])) for t, d in tgt.select("t", "dst").iter_rows()]
    assert got["b1_recv_unique_senders_24h"].to_list() == want
    cut = 2500
    a = b1_unique_senders_24h(tx.filter(pl.col("t") < cut), tgt.filter(pl.col("t") < cut))
    assert a.equals(got.head(a.height))
    assert bv.check_b1_features(got, tgt["tx_id"]) == []
    _ = dt


def test_seed_average_rank_does_not_use_tx_order_for_ties():
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "scripts/bank070/eval_tabular.py"
    spec = importlib.util.spec_from_file_location("eval_tabular", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    day = np.array([6, 6, 6, 6, 7, 7])
    r = m.day_rank(np.array([0.5, 0.5, 0.9, 0.1, 0.3, 0.3]), day)
    assert r.tolist() == [0.625, 0.625, 1.0, 0.25, 0.75, 0.75]      # 동점은 같은 값, 최고는 1
