"""GNN · Residual MLP forward 를 손 계산(numpy, 반복문)과 대조 + 방향 · 재색인 · 순서 · 메시지 차단 성질.

PyG 를 거치지 않고 가중치만 꺼내 식 그대로 다시 계산한다. 작은 그래프: 계좌 5개, 다중 간선 · 자기 이체 · 고립 계좌 포함.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from whiteeye.baselines.models import build_mlp
from whiteeye.dl070.pyg_models import build_gnn, degree_hist
from whiteeye.models.snapshot_gnn import EdgeGNN

KINDS = ["gine", "gine_mean", "gat_pyg", "pna_pyg"]
H = 8
CFG = {"hidden": H, "layers": 1, "gat": {"heads": 2},
       "pna": {"aggregators": ["mean", "min", "max", "std"], "scalers": ["identity", "amplification", "attenuation"], "towers": 1}}
N = 5
#                     0→1  0→1(다중)  1→2  2→2(자기)  4→1         계좌 3 은 고립
EI = torch.tensor([[0, 0, 1, 2, 4], [1, 1, 2, 2, 1]])
EA = torch.tensor([[1., 0., 2.], [-1., .5, 0.], [.3, .3, .3], [2., -1., 1.], [0., 1., -2.]])
TS, TD = torch.tensor([0, 3, 2, 4]), torch.tensor([1, 2, 2, 3])      # 과거에 있던 쌍 · 고립 송신 · 자기 이체 · 고립 수취
TX = torch.tensor([[1., 2.], [0., -1.], [.5, .5], [-2., 1.]])


def model(kind, layers=1, seed=0):
    torch.manual_seed(seed)
    return build_gnn(kind, 3, 2, {**CFG, "layers": layers}, EI, N).eval()


def out(m, ei=EI, ea=EA, s=TS, t=TD, x=TX, n=N):
    with torch.no_grad():
        return m(torch.ones(n, 1), ei, ea, s, t, x)


# ------------------------------------------------------------------------------------------------ numpy 손 계산
def A(t):
    return t.detach().double().numpy()


def lin(m, x):
    y = x @ A(m.weight).T
    return y + A(m.bias) if getattr(m, "bias", None) is not None else y


def relu(x):
    return np.maximum(x, 0)


def mlp2(seq, x):
    return lin(seq[2], relu(lin(seq[0], x)))


def layer_norm(m, x):
    mu = x.mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(((x - mu) ** 2).mean(-1, keepdims=True) + 1e-5) * A(m.weight) + A(m.bias)


def np_gine(conv, h, src, dst, e, mean=False):
    agg, cnt = np.zeros_like(h), np.zeros(len(h))
    for k in range(len(src)):                                 # 간선 하나씩: 보낸 쪽 상태 + 엣지 → ReLU → 받는 쪽에 더함
        agg[dst[k]] += relu(h[src[k]] + lin(conv.lin, e[k]))
        cnt[dst[k]] += 1
    if mean:
        agg /= np.maximum(cnt, 1)[:, None]
    return mlp2(conv.nn, agg + h)                             # eps = 0


def np_gat(conv, h, src, dst, e):
    K, C = conv.heads, conv.out_channels
    L, R = lin(conv.lin_l, h).reshape(-1, K, C), lin(conv.lin_r, h).reshape(-1, K, C)
    att, o = A(conv.att)[0], np.zeros((len(h), K, C))
    E = lin(conv.lin_edge, e).reshape(-1, K, C)
    for i in range(len(h)):
        ks = [k for k in range(len(src)) if dst[k] == i]
        if not ks:
            continue
        z = np.stack([L[src[k]] + R[i] + E[k] for k in ks])
        a = (np.where(z > 0, z, 0.2 * z) * att).sum(-1)       # (간선, head)
        w = np.exp(a) / np.exp(a).sum(0)
        o[i] = sum(w[j][:, None] * L[src[k]] for j, k in enumerate(ks))      # 엣지 값은 가중치에만 들어간다
    return o.reshape(len(h), -1) + A(conv.bias)


def np_pna(conv, h, src, dst, e, deg_hist):
    d = np.arange(len(deg_hist))
    avg_log = (np.log(d + 1) * deg_hist).sum() / deg_hist.sum()
    O = np.zeros((len(h), 12 * h.shape[1]))
    for i in range(len(h)):
        ks = [k for k in range(len(src)) if dst[k] == i]
        if not ks:
            continue
        M = np.stack([lin(conv.pre_nns[0][0], np.concatenate([h[i], h[src[k]], lin(conv.edge_encoder, e[k])])) for k in ks])
        sd = np.sqrt(np.maximum((M ** 2).mean(0) - M.mean(0) ** 2, 1e-5))
        sd[sd <= math.sqrt(1e-5)] = 0
        g = np.concatenate([M.mean(0), M.min(0), M.max(0), sd])
        ld = math.log(len(ks) + 1)
        O[i] = np.concatenate([g, g * ld / avg_log, g * avg_log / ld])
    return lin(conv.lin, lin(conv.post_nns[0][0], np.concatenate([h, O], 1)))


def np_forward(m, kind, ei=EI, ea=EA, s=TS, t=TD, x=TX, n=N):
    src, dst, e = ei[0].numpy(), ei[1].numpy(), lin(m.edge_enc, A(ea))
    h = np.repeat(lin(m.node_in, np.ones((1, 1))), n, 0)
    if kind == "gat_pyg":
        for end in (dst, src):
            for i in range(n):
                if (end == i).any():
                    h[i] = h[i] + relu(e[end == i]).mean(0)
    for f, r, nm in zip(m.fwd, m.rev, m.norm):
        if kind in ("gine", "gine_mean"):
            a, b = np_gine(f, h, src, dst, e, kind == "gine_mean"), np_gine(r, h, dst, src, e, kind == "gine_mean")
        elif kind == "gat_pyg":
            a, b = np_gat(f, h, src, dst, e), np_gat(r, h, dst, src, e)
        else:
            a, b = (np_pna(f, h, src, dst, e, degree_hist(EI[1], N).numpy()), np_pna(r, h, dst, src, e, degree_hist(EI[0], N).numpy()))
        h = layer_norm(nm, h + relu(a + b))
    z = np.concatenate([h[s.numpy()], h[t.numpy()], A(x)], 1)
    return lin(m.cls[3], relu(lin(m.cls[0], z)))[:, 0]


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("kind", KINDS)
def test_forward_equals_hand_calculation(kind, layers):
    m = model(kind, layers)
    np.testing.assert_allclose(out(m).numpy(), np_forward(m, kind), rtol=2e-4, atol=2e-5)


def test_gine_with_simple_weights_by_head():
    """가중치를 단순하게 놓고 사람이 계산한 값과 대조. 은닉 1, 엣지 값 = 금액, 모든 선형층 = 항등(편향 0), 노드 초기값 0.
    계좌 1 은 0 에게서 1 · 2, 4 에게서 4 를 받고 2 로 8 을 보낸다 → 받은 합 7, 보낸 합 8. 계좌 2 는 1 에게서 8, 자기 이체 16."""
    m = EdgeGNN(1, 1, hidden=1, layers=1)
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        for l in (m.edge_enc, m.fwd[0].lin, m.fwd[0].nn[0], m.fwd[0].nn[2], m.rev[0].lin, m.rev[0].nn[0], m.rev[0].nn[2]):
            l.weight.fill_(1.0)
        m.norm = torch.nn.ModuleList([torch.nn.Identity()])
        h = m.embed(torch.ones(N, 1), EI, torch.tensor([[1.], [2.], [8.], [16.], [4.]]))
    #                     보낸 1+2 | 받은 7 + 보낸 8 | 받은 8+16 + 보낸 16 | 고립 | 보낸 4
    assert h[:, 0].tolist() == [3.0, 15.0, 40.0, 0.0, 4.0]


@pytest.mark.parametrize("kind", KINDS)
def test_edge_direction(kind):
    """간선을 뒤집으면 값이 달라진다. 정 · 역방향 층까지 서로 바꾸면 원래 임베딩으로 돌아온다(방향 처리가 정확히 대칭)."""
    m = model(kind, 2)
    a, b = out(m), out(m, ei=EI.flip(0))
    assert (a - b).abs().max() > 1e-3
    with torch.no_grad():
        h = m.embed(torch.ones(N, 1), EI, EA)
        m.fwd, m.rev = m.rev, m.fwd
        h2 = m.embed(torch.ones(N, 1), EI.flip(0), EA)
    torch.testing.assert_close(h, h2, atol=2e-6, rtol=1e-4)


@pytest.mark.parametrize("kind", KINDS)
def test_account_relabel_and_edge_order_do_not_matter(kind):
    m = model(kind, 2)
    a = out(m)
    p = torch.tensor([3, 0, 4, 2, 1])
    torch.testing.assert_close(a, out(m, ei=p[EI], s=p[TS], t=p[TD]), atol=2e-6, rtol=1e-4)
    q = torch.tensor([4, 2, 0, 3, 1])
    torch.testing.assert_close(a, out(m, ei=EI[:, q], ea=EA[q]), atol=2e-6, rtol=1e-4)
    assert (a - out(m, ea=EA[q])).abs().max() > 1e-3          # 엣지 특성만 섞이면 달라져야 한다


@pytest.mark.parametrize("kind", KINDS)
def test_neighbours_isolated_and_endpoints(kind):
    """이웃 간선을 지우면 그 이웃의 출력만 바뀌고, 고립 계좌끼리는 같은 값이며, 송신 · 수취를 바꾸면 달라진다."""
    m = model(kind, 1)
    x0 = torch.ones(N + 1, 1)                                  # 계좌 3 · 5 고립
    with torch.no_grad():
        h = m.embed(x0, EI, EA)
        g = m.embed(x0, EI[:, 1:], EA[1:])                     # 0→1 한 건 제거(1층이면 0 · 1 만 영향)
    torch.testing.assert_close(h[3], h[5])
    ch = (h - g).abs().max(1).values > 1e-5
    # gat_pyg 는 노드 초기값에 이미 1홉 엣지 평균이 들어 있어 1층으로 2홉까지 본다(다른 모델보다 1홉 넓음)
    assert ch.tolist() == ([True, True, True, False, True, False] if kind == "gat_pyg" else [True, True, False, False, False, False])
    assert (out(m) - out(m, s=TD, t=TS)).abs()[[0, 1, 3]].min() > 1e-4


@pytest.mark.parametrize("kind", KINDS)
def test_nomsg_is_one_hidden_layer_mlp_on_target_features(kind):
    """메시지를 막으면 노드 상태가 상수라 '대상 특성 → 은닉 1층(ReLU) → 로짓' MLP 와 정확히 같다(정규화 · 잔차 · 엣지 인코더 미사용)."""
    m = model(kind, 2)
    none = (EI[:, :0], EA[:0])
    x = torch.randn(6, 2, generator=torch.Generator().manual_seed(0))
    s, t = torch.tensor([0, 1, 2, 3, 4, 0]), torch.tensor([1, 1, 3, 2, 0, 4])
    a = out(m, *none, s, t, x)
    with torch.no_grad():
        W, c = m.cls[0].weight, m.node_in(torch.ones(1, 1))[0]
        b0 = m.cls[0].bias + W[:, :2 * H] @ torch.cat([c, c])
        b = m.cls[3](torch.relu(x @ W[:, 2 * H:].T + b0)).squeeze(1)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    m.train()
    m(torch.ones(N, 1), *none, s, t, x).sum().backward()
    used = {n.split(".")[0] for n, p in m.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    assert used == {"node_in", "cls"}


def test_resmlp_hand_calculation():
    torch.manual_seed(0)
    m = build_mlp(5, "resmlp", width=8, blocks=3, dropout=0.1).eval()
    x = torch.randn(7, 5)
    h = lin(m.inp, A(x))
    for b in m.blocks:
        h = h + lin(b.f[4], relu(lin(b.f[1], layer_norm(b.f[0], h))))
    with torch.no_grad():
        got = m(x)[:, 0].numpy()
    np.testing.assert_allclose(got, lin(m.out[2], relu(layer_norm(m.out[0], h)))[:, 0], rtol=1e-4, atol=1e-5)


def test_output_is_raw_logit_and_dropout_only_in_head():
    m = model("gine", 2)
    assert isinstance(m.cls[-1], torch.nn.Linear) and m.cls[-1].out_features == 1
    assert [n for n, x in m.named_modules() if isinstance(x, torch.nn.Dropout)] == ["cls.2"]
    with torch.no_grad():
        m.cls[3].bias += 100.0
    assert out(m).min() > 50                                  # 시그모이드가 없다(손실이 with_logits 라서 맞다)
