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
    monkeypatch.setattr(L, "fold_matrix", lambda D, fs, days, *a: D.X)
    base = dict(steps=250, batch=512, n_eval=5, width=32, blocks=1, hidden=16, k=64)
    return L.run_fold(D or Toy(), {**base, **cfg}, 5, 0, "cpu")


def test_pair_flag_solves_pair_task_and_absence_does_not(monkeypatch):
    ap = lambda **c: _run(monkeypatch, c)[0]["ap"]  # noqa: E731
    base = Toy().y[Toy().day == 5].mean()
    assert ap(enc="nbr", pair=True, agg="max", count=False) > 0.97
    assert ap(enc="nbr", pair=False, agg="max", count=False) < base + 0.12      # 쌍을 모르면 무작위 수준
    assert ap(enc="nbr", pair=True, agg="max", count=False, shuffle_nbr=True) < base + 0.12


@pytest.mark.parametrize("cfg", [dict(), dict(enc="gine"), dict(enc="pna"), dict(enc="gine", gine_aggr="mean", fuse="late"), dict(enc="nbr", agg="attn", time="sin"),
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


def test_fold_matrix_drop_and_xform():
    """학습일 통계만 쓰는지, 뺄 열이 one-hot · 결측 표시까지 빠지는지, 범위를 벗어난 값이 눌리는지."""
    from whiteeye.dl070.data import Bank070
    r = np.random.default_rng(0)
    n = 900
    day = np.repeat([1, 2, 5], 300)
    X = np.stack([day.astype(float), r.normal(size=n), r.integers(0, 3, n)], 1).astype(np.float32)
    X[::7, 1] = np.nan
    D = Bank070(np.arange(n), day, np.zeros(n, np.int8), X, ["weekday", "v", "c_code"], {"tx": ["weekday", "v", "c_code"]}, ["c_code"],
                np.zeros(n), np.zeros(n), "012", "x")
    full = L.fold_matrix(D, "tx", (1, 2))
    assert full.shape[1] == 6 and full[day == 5, 0].min() > full[day < 5, 0].max()
    assert L.fold_matrix(D, "tx", (1, 2), ("weekday", "v")).shape[1] == 3
    for x in ("clip", "quantile"):
        M = L.fold_matrix(D, "tx", (1, 2), (), x)
        assert M[day == 5, 0].max() <= M[day < 5, 0].max() + 1e-6 or x == "quantile"
        E = Bank070(D.tx_id, day, D.y, X.copy(), D.cols, D.groups, D.cat_cols, D.src, D.dst, "012", "x")
        E.X[day == 5] *= 3
        assert np.allclose(L.fold_matrix(E, "tx", (1, 2), (), x)[day < 5], M[day < 5])      # 검증일 값이 학습일 변환을 바꾸지 않는다
    with pytest.raises(KeyError):
        L.fold_matrix(D, "tx", (1, 2), ("없는열",))


def test_gaussian_and_gan_snapshots():
    """가우스 대조가 평균 · 공분산을 맞추는지, 중간 표본 저장이 GAN 결과를 바꾸지 않는지."""
    from whiteeye.dl070 import augment as A
    torch.manual_seed(0)
    P = torch.randn(40, 5) @ torch.randn(5, 5) + 3
    Q = A.gaussian(P, 200_000, torch.Generator().manual_seed(1))
    assert torch.allclose(Q.mean(0), P.mean(0), atol=0.05) and torch.allclose(torch.cov(Q.T), torch.cov(P.T), atol=0.15)
    cfg = dict(noise=4, hidden=8, steps=6, critic_steps=2, lr=1e-3, gp=10.0, batch=16)
    out = []
    for snaps in (None, {3: None, 6: None}):
        torch.manual_seed(0)
        out.append(A.wgan_gp(P, 10, torch.Generator().manual_seed(2), cfg, log=lambda *_: None, snaps=snaps)[0])
    assert torch.equal(*out) and snaps[3].shape == (10, 5) and not torch.equal(snaps[3], snaps[6])


def test_random_position_test_is_calibrated_and_finds_signal():
    import importlib.util
    from pathlib import Path

    from sklearn.metrics import average_precision_score
    f = Path(__file__).resolve().parents[1] / "scripts/bank070/random_lab.py"
    spec = importlib.util.spec_from_file_location("random_lab", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rng = np.random.default_rng(0)
    y = {3: (rng.random(800) < .03).astype(int), 4: (rng.random(600) < .03).astype(int)}
    rank = lambda s: np.argsort(np.argsort(-s, 1), 1) + 1  # noqa: E731
    s = rng.random((1, 800))
    assert abs(m.ap_from_rank(rank(s)[:, y[3] == 1])[0] - average_precision_score(y[3], s[0])) < 1e-12
    R = {("잡음", d): rank(rng.random((3, len(v)))) for d, v in y.items()}
    R |= {("신호", d): rank(rng.random((3, len(v))) + .5 * v) for d, v in y.items()}
    obs, null = m.test(R, y, 500, rng)                      # 이름 순서: 신호, 잡음
    assert (null[0] >= obs[0]).mean() < .01 and (null[1] >= obs[1]).mean() > .01
    assert abs(null.mean() - .04) < .02                     # 무작위 AP 는 기본율 근처


def test_injected_signal_needs_neighbors(monkeypatch):
    """표식은 이웃 거래에만 있으므로 이웃을 보는 모델만 풀 수 있다."""
    D = Toy(8000, 800)
    D.y = (np.random.default_rng(3).random(len(D.t)) < .08).astype(np.int8)
    ap = {k: _run(monkeypatch, dict(relinj=1, steps=400, **c), D)[0]["ap"]
          for k, c in dict(none=dict(), gine=dict(enc="gine"), pna=dict(enc="pna"), nbr=dict(enc="nbr", agg="max")).items()}
    base = D.y[D.day == 5].mean()
    assert ap["none"] < base + .08 and min(ap["pna"], ap["nbr"]) > .9, ap
    assert base + .15 < ap["gine"] < .9, ap          # 합 집계 GINE 은 전달은 되지만 같은 갱신 횟수에서 훨씬 덜 찾는다
