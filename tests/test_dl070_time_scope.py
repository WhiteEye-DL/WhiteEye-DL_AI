"""E04 그래프 시간 범위 시험: 직전 분까지의 과거 간선만 예측을 바꾸고, 같은 분 · 미래 · 자기 자신은 바꾸지 않는다."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from test_bank070_dl import make_data  # noqa: E402
from test_dl070_lab import Toy  # noqa: E402

from whiteeye.dl070 import lab as L  # noqa: E402

CFG = dict(enc="nbr", steps=40, batch=512, n_eval=2, width=32, blocks=1, hidden=16, k=64)


def extend(D, edges):
    """(송신, 수취, 시각, 특성값) 거래를 뒤에 덧붙인 복사본. 앞의 거래 번호는 그대로다."""
    E = Toy.__new__(Toy)
    s, d, t, x = map(np.array, zip(*edges))
    E.src, E.dst, E.t = np.append(D.src, s), np.append(D.dst, d), np.append(D.t, t).astype(np.int64)
    E.X = np.append(D.X, x[:, None], 0).astype(np.float32)
    E.y, E.day, E.tx_id = np.append(D.y, np.zeros(len(s), np.int8)), E.t // 1440, np.arange(len(E.t))
    return E


def scores(monkeypatch, D, cutoff):
    monkeypatch.setattr(L, "fold_matrix", lambda D, fs, days, *a: D.X)
    sc = L.run_fold(D, {**CFG, "cutoff": cutoff}, 5, 0, "cpu")[1]
    return dict(zip(sc["tx_id"].tolist(), sc["score"].tolist()))


@pytest.fixture(scope="module")
def toy():
    D = Toy(3000, 40)
    day5 = np.flatnonzero(D.day == 5)
    return D, int(day5[len(day5) // 2])                  # 9/6 한낮의 거래 하나를 대상으로 본다


@pytest.mark.parametrize("cutoff", ["day", "minute"])
def test_added_edges(monkeypatch, toy, cutoff):
    D, i = toy
    s, d, t = D.src[i], D.dst[i], D.t[i]
    base = scores(monkeypatch, D, cutoff)
    # 같은 계좌의 거래를 네 역할 모두에 넣는다
    add = lambda when: extend(D, [(s, 1, when, 9.), (1, s, when, 9.), (2, d, when, 9.), (d, 2, when, 9.)])  # noqa: E731
    for when in (t, t + 1, 6 * 1440 - 1):                 # 같은 분, 1분 뒤, 그날 끝
        assert scores(monkeypatch, add(when), cutoff)[i] == pytest.approx(base[i], abs=1e-6), when
    moved = abs(scores(monkeypatch, add(t - 1), cutoff)[i] - base[i])
    assert (moved > 1e-3) is (cutoff == "minute"), moved  # 직전 분 간선은 minute 에서만 예측을 바꾼다
    assert 5 * 1440 < t - 1


@pytest.mark.parametrize("cutoff", ["day", "minute"])
def test_changed_values(monkeypatch, toy, cutoff):
    """간선을 더하지 않고 이미 있는 거래의 값 · 상대만 바꾼다."""
    D, i = toy
    same = (D.src == D.src[i]) | (D.dst == D.src[i]) | (D.src == D.dst[i]) | (D.dst == D.dst[i])
    base = scores(monkeypatch, D, cutoff)
    late, early = (D.t >= D.t[i]) & (np.arange(len(D.t)) != i), (D.day == 5) & (D.t < D.t[i]) & same
    assert late.sum() and early.sum()
    for m, want in ((late, False), (early, cutoff == "minute")):
        E = extend(D, [(0, 1, D.t[-1], 0.)])
        E.X[:-1][m] += 5
        if m is late:
            E.src[:-1][m], E.dst[:-1][m] = D.src[i], D.dst[i]
        moved = abs(scores(monkeypatch, E, cutoff)[i] - base[i])
        assert (moved > 1e-3) is want and (want or moved < 1e-6), moved


def test_target_is_never_its_own_neighbor(toy):
    D, _ = toy
    for cutoff in ("day", "minute"):
        for ix, _, _ in L.neighbors(D, 64, cutoff):
            assert not (ix == np.arange(len(D.t))[:, None]).any()
            hit = ix >= 0
            lim = (D.day * 1440 if cutoff == "day" else D.t)[:, None]
            assert (D.t[np.maximum(ix, 0)] < lim)[hit].all()


def test_day_history_matches_brute_force(tmp_path):
    """전날까지 이력: 손으로 센 값과 같고, 같은 날 · 미래 거래를 바꿔도 변하지 않으며, 원래(직전 분) 값과는 다르다."""
    import json

    import polars as pl
    d = make_data(tmp_path / "a", n_per_day=80, bank="012", n_acc=30)
    cols = ["src_out_cnt", "dst_in_cnt", "pair_cnt", "pair_dt_last", "src_age", "dst_in_uniq", "src_out_cnt_1440m", "src_out_amt_sum", "src_dt_last_any"]
    e = pl.read_parquet(d / "edges.parquet")
    e = e.with_columns((pl.col("t") + pl.Series(np.random.default_rng(1).integers(0, 1440, e.height))).alias("t"), (pl.col("dst") - 6).alias("dst"))
    e.write_parquet(d / "edges.parquet")
    f = pl.read_parquet(d / "features.parquet").drop("src_out_cnt", "dst_in_cnt", "pair_cnt")
    f.with_columns(pl.lit(-7.0).alias(c) for c in cols).write_parquet(d / "features.parquet")
    g = {"basic": ["log_amt_paid_usd", "fmt_code"], "hist": [c for c in cols if not c.startswith("pair") and "uniq" not in c],
         "rel": ["pair_cnt", "pair_dt_last", "dst_in_uniq"], "mask": ["dst_snap_seen"], "categorical": {"fmt_code": {}}}
    (d / "feature_groups.json").write_text(json.dumps(g), "utf-8")
    D = L.load(d, False)
    E = L.day_history(D)
    assert E is L.day_history(D) and (D.X[:, D.cols.index("pair_cnt")] == -7).all()
    v = {c: E.X[:, E.cols.index(c)] for c in cols}
    amt = np.expm1(np.nan_to_num(D.X[:, D.cols.index("log_amt_paid_usd")].astype(float)))
    for i in range(0, len(D.t), 5):
        past, out, inn = D.day < D.day[i], D.src == D.src[i], D.dst == D.dst[i]
        pair, anyw = past & out & inn, past & (out | (D.dst == D.src[i]))
        assert v["src_out_cnt"][i] == (past & out).sum() and v["dst_in_cnt"][i] == (past & inn).sum() and v["pair_cnt"][i] == pair.sum()
        assert v["dst_in_uniq"][i] == len(set(D.src[past & inn]))
        assert v["src_out_cnt_1440m"][i] == (past & out & (D.day == D.day[i] - 1)).sum()
        assert v["src_out_amt_sum"][i] == pytest.approx(amt[past & out].sum(), rel=1e-4, abs=1e-3)
        for c, m, pick in (("pair_dt_last", pair, max), ("src_dt_last_any", anyw, max), ("src_age", anyw, min)):
            assert (np.isnan(v[c][i]) if not m.any() else v[c][i] == D.t[i] - pick(D.t[m])), (c, i)
    D2 = L.load(d, False)
    m = D2.day == 5
    D2.src[m], D2.dst[m], D2.X[m, 0] = D2.dst[m], D2.src[m], 3.
    assert np.array_equal(L.day_history(D2).X[D.day < 5][:, 2:], E.X[D.day < 5][:, 2:], equal_nan=True)


def test_hist_day_setting_reaches_the_model(tmp_path):
    D = L.load(make_data(tmp_path / "a", n_per_day=80, bank="012", n_acc=30), False)
    cfg = dict(target="tx_hist_rel", steps=6, batch=64, n_eval=2, width=16, blocks=1)
    a, b = (L.run_fold(D, {**cfg, "hist": h}, 5, 0, "cpu")[1]["score"] for h in ("minute", "day"))
    assert not np.allclose(a, b)
