import numpy as np
import pytest
import torch

from whiteeye.baselines.losses import group_size_weights, lgbm_focal_objective, torch_loss
from whiteeye.baselines.sampling import hash_unit, label_limited_mask, negative_undersample, positive_resample


def test_focal_gradient_matches_numeric():
    alpha, gamma = 0.25, 2.0
    obj = lgbm_focal_objective(alpha, gamma)
    z = np.array([-3.0, -0.5, 0.0, 0.7, 2.5, -1.2])
    y = np.array([1, 1, 0, 0, 1, 0], dtype=float)
    g, h = obj(y, z)
    eps = 1e-5
    for i in range(len(z)):
        def L(zz):
            t = torch.tensor([zz], dtype=torch.float64)
            return float(torch_loss("focal", t, torch.tensor([y[i]], dtype=torch.float64), alpha=alpha, gamma=gamma))
        num = (L(z[i] + eps) - L(z[i] - eps)) / (2 * eps)
        assert g[i] == pytest.approx(num, rel=1e-4, abs=1e-8)
    assert (h > 0).all()


def test_focal_gamma0_equals_alpha_weighted_bce():
    z = torch.randn(50, dtype=torch.float64)
    y = (torch.rand(50) < 0.3).double()
    f = torch_loss("focal", z, y, alpha=0.5, gamma=0.0)
    b = torch_loss("bce", z, y)
    assert float(f) == pytest.approx(0.5 * float(b))


def test_mask_excludes_samples():
    z = torch.tensor([5.0, -5.0, 0.0])
    y = torch.tensor([0.0, 1.0, 1.0])
    full = torch_loss("bce", z, y)
    only_last = torch_loss("bce", z[2:], y[2:])
    masked = torch_loss("bce", z, y, mask=torch.tensor([0.0, 0.0, 1.0]))
    assert float(masked) == pytest.approx(float(only_last)) and float(full) > float(masked)


def test_group_size_weights():
    y = np.array([1, 1, 1, 1, 0])
    gs = np.array([4, 4, 1, np.nan, np.nan])
    w = group_size_weights(y, gs, 1.0, "unit")
    assert w[4] == 1.0 and w[y == 1].mean() == pytest.approx(1.0)
    assert w[0] == pytest.approx(w[1]) and w[2] == pytest.approx(4 * w[0]) and w[3] == pytest.approx(w[2])
    w2 = group_size_weights(y, gs, 1.0, "exclude")
    assert w2[3] == 0


def test_sampling_deterministic_and_label_limited_keeps_labels():
    tx = np.arange(10000)
    y = (hash_unit(tx, 7) < 0.02).astype(int)
    a = negative_undersample(y, tx, 0.1, 42)
    assert np.array_equal(a, negative_undersample(y, tx, 0.1, 42))
    assert y[a].sum() == y.sum() and 0.05 < (y[a] == 0).sum() / (y == 0).sum() < 0.15
    r = positive_resample(y, 3.0, 0)
    assert y[r].sum() == 3 * y.sum()
    gid = np.where(y == 1, tx % 7, -1)
    y_before = y.copy()
    m = label_limited_mask(y, gid, 0.5, "group", 0)
    assert np.array_equal(y, y_before)          # 라벨 값은 바뀌지 않음
    assert (m[y == 0] == 1).all()               # 음성은 모두 '앎'
    hidden = (m == 0) & (y == 1)
    assert hidden.any() and not (m[y == 1] == 0).all()
    # 같은 그룹은 함께 숨김
    for g in np.unique(gid[hidden]):
        assert (m[(gid == g) & (y == 1)] == 0).all()
