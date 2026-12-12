"""dl070.lab — 이웃 번호 표가 미래를 보지 않는지, 손으로 센 값과 같은지, 학습이 되는지."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from whiteeye.dl070 import lab as L  # noqa: E402


class Toy:
    """특성 1열(잡음)짜리 작은 거래망. 정답은 '이번 쌍이 전날까지 거래한 적이 있는가'."""

    def __init__(self, n=6000, acct=60, seed=0):
        r = np.random.default_rng(seed)
        self.t = np.sort(r.integers(0, 6 * 1440, n)).astype(np.int64)
        self.day = self.t // 1440
        self.src, self.dst = r.integers(0, acct, n), r.integers(0, acct, n)
        self.tx_id = np.arange(n)
        self.X = r.normal(size=(n, 1)).astype(np.float32)
        self.y = np.array([int(((self.src == s) & (self.dst == d) & (self.day < k)).any()) for s, d, k in zip(self.src, self.dst, self.day)], np.int8)


@pytest.mark.parametrize("cutoff", ["day", "minute"])
def test_neighbors_match_brute_force(cutoff):
    D = Toy(400, 12)
    D.t[100:110] = D.t[100]            # 같은 시각 묶음
    D.t = np.sort(D.t)
    D.day = D.t // 1440
    nb = L.neighbors(D, 5, cutoff)
    for i in range(0, 400, 7):
        past = (D.day < D.day[i]) if cutoff == "day" else (D.t < D.t[i])
        want = {"src_out": (D.src == D.src[i], D.dst == D.dst[i]), "src_in": (D.dst == D.src[i], D.src == D.dst[i]),
                "dst_in": (D.dst == D.dst[i], D.src == D.src[i]), "dst_out": (D.src == D.dst[i], D.dst == D.src[i])}
        for r, (ix, cnt, pair) in zip(L.ROLES, nb):
            m = want[r][0] & past
            assert cnt[i] == m.sum()
            got = ix[i][ix[i] >= 0]
            assert len(got) == min(5, m.sum()) and m[got].all()
            assert np.array_equal(np.sort(D.t[got]), np.sort(D.t[m])[-len(got):] if len(got) else [])
            assert np.array_equal(pair[i][ix[i] >= 0], want[r][1][got])


def _run(monkeypatch, cfg, D=None):
    monkeypatch.setattr(Toy, "cols", ["f"], raising=False)
    monkeypatch.setattr(Toy, "feature_names", lambda self, fs: ["f"], raising=False)
    monkeypatch.setattr(L, "fold_matrix", lambda D, fs, days: D.X)
    base = dict(steps=250, batch=512, n_eval=5, width=32, blocks=1, hidden=16, k=64)
    return L.run_fold(D or Toy(), {**base, **cfg}, 5, 0, "cpu")


def test_pair_flag_solves_pair_task_and_absence_does_not(monkeypatch):
    ap = lambda **c: _run(monkeypatch, c)[0]["ap"]  # noqa: E731
    base = Toy().y[Toy().day == 5].mean()
    assert ap(enc="nbr", pair=True, agg="max", count=False) > 0.97
    assert ap(enc="nbr", pair=False, agg="max", count=False) < base + 0.12      # 쌍을 모르면 무작위 수준
    assert ap(enc="nbr", pair=True, agg="max", count=False, shuffle_nbr=True) < base + 0.12


@pytest.mark.parametrize("cfg", [dict(), dict(enc="gine"), dict(enc="gine", gine_aggr="mean", fuse="late"), dict(enc="nbr", agg="attn", time="sin"),
                                 dict(enc="nbr", agg="sum", cutoff="minute"), dict(head="gnn", opt="adam", batch=None, pos_weight="ratio"),
                                 dict(loss="focal", pos_per_batch=8, clip=1.0), dict(permute=True),
                                 dict(lgbm=dict(n_estimators=3, min_child_samples=5))])
def test_all_options_run_and_repeat(monkeypatch, cfg):
    a, sa, h = _run(monkeypatch, {**cfg, "steps": 12, "n_eval": 3})
    b, sb, _ = _run(monkeypatch, {**cfg, "steps": 12, "n_eval": 3})
    assert np.array_equal(sa["score"], sb["score"]) and len(h) == 3 and a["n_pos_val"] == b["n_pos_val"]


def test_future_and_val_labels_do_not_change_scores(monkeypatch):
    """검증일 뒤의 거래와 검증일 라벨을 바꿔도 점수가 같아야 한다."""
    D, E = Toy(), Toy()
    E.y[E.day == 5] = 1 - E.y[E.day == 5]
    a = _run(monkeypatch, dict(enc="nbr", pair=True, cutoff="minute", steps=20), D)[1]["score"]
    b = _run(monkeypatch, dict(enc="nbr", pair=True, cutoff="minute", steps=20), E)[1]["score"]
    assert np.array_equal(a, b)
    F = Toy()
    late = F.t >= F.t[F.day == 5].max()
    F.src[late], F.X[late] = 0, 99
    i = D.t[D.day == 5] < F.t[F.day == 5].max()
    c = _run(monkeypatch, dict(enc="nbr", pair=True, cutoff="minute", steps=20), F)[1]["score"]
    assert np.allclose(a[i], c[i])


def test_unknown_option_is_rejected(monkeypatch):
    with pytest.raises(KeyError):
        _run(monkeypatch, dict(tyop=1))
