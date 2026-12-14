"""GAT 메시지 전달 재현 시험 — 노드 초기값이 상수일 때 어텐션 GNN 이 이웃 거래를 쓰는가(작은 합성 그래프, CPU).

구조 네 가지를 비교한다. 팀원 코드를 불러오거나 고치지 않고, 같은 구조(PyG GATConv · GATv2Conv + 엣지 특성 + 계좌마다 같은 초기값)만 따로 만든다.
- const  : 초기값이 모든 계좌에서 같다(학습되는 벡터여도 같다). 엣지 특성은 어텐션 가중치에만 쓰인다 → 이웃 값이 바뀌어도 출력이 같다
- profile: 초기값에 계좌별 관측 프로필을 더한다 → 이웃 계좌의 프로필은 전달된다
- edgeinit: 저장소 gat_pyg. 초기값에 그 계좌의 과거 엣지 인코딩 평균을 더한다 → 이웃 거래 내용이 전달된다
- gine   : 메시지 = 이웃 + 엣지 특성(대조)
손 계산 대조 · 방향 · 이웃 0건 시험은 test_dl070_forward.py, 구별할 수 없는 구조는 test_dl070_expressivity.py 에 있다.
"""
from __future__ import annotations

import pytest
import torch
from torch import nn
from torch_geometric.nn import GATConv, GATv2Conv

from whiteeye.dl070.pyg_models import build_gnn

N, E_DIM, H, M = 12, 3, 16, 60
G = torch.Generator().manual_seed(0)
EI = torch.stack([torch.randint(0, 6, (M,), generator=G), torch.randint(6, N, (M,), generator=G)])     # 0~5 → 6~11
EA, PROFILE = torch.randn(M, E_DIM, generator=G), torch.randn(N, 4, generator=G)
TS, TD, TX = torch.arange(6), torch.arange(6, 12), torch.randn(6, 2, generator=G)
KINDS = ["const_gat", "const_gatv2", "profile", "edgeinit", "gine"]


class ConstGAT(nn.Module):
    """계좌마다 같은(학습되는) 초기 벡터 + GAT 2층 + 잔차. profile=True 면 계좌 프로필을 더한다."""

    def __init__(self, conv, profile=False):
        super().__init__()
        self.prior, self.edge_enc = nn.Parameter(torch.randn(H)), nn.Linear(E_DIM, H)
        self.prof = nn.Linear(PROFILE.shape[1], H) if profile else None
        self.fwd, self.rev = (nn.ModuleList(conv(H, H // 4, heads=4, edge_dim=H, add_self_loops=False) for _ in range(2)) for _ in range(2))
        self.norm = nn.ModuleList(nn.LayerNorm(H) for _ in range(2))
        self.cls = nn.Sequential(nn.Linear(2 * H + TX.shape[1], H), nn.ReLU(), nn.Linear(H, 1))

    def embed(self, ei, ea, prof):
        h = self.prior.expand(N, -1)
        if self.prof is not None:
            h = h + self.prof(prof)
        e = self.edge_enc(ea)
        for f, r, n in zip(self.fwd, self.rev, self.norm):
            h = n(h + torch.relu(f(h, ei, e) + r(h, ei.flip(0), e)))
        return h


class Repo(nn.Module):
    """저장소 모델을 같은 부르기 방식으로 감싼 것."""

    def __init__(self, kind):
        super().__init__()
        self.m = build_gnn(kind, E_DIM, TX.shape[1], {"hidden": H, "layers": 2, "gat": {"heads": 4}})
        self.cls = self.m.cls

    def embed(self, ei, ea, prof):
        return self.m.embed(torch.ones(N, 1), ei, ea)


def make(kind, seed=0):
    torch.manual_seed(seed)
    return {"const_gat": lambda: ConstGAT(GATConv), "const_gatv2": lambda: ConstGAT(GATv2Conv), "profile": lambda: ConstGAT(GATConv, True),
            "edgeinit": lambda: Repo("gat_pyg"), "gine": lambda: Repo("gine")}[kind]()


def run(m, ei=EI, ea=EA, prof=PROFILE):
    h = m.embed(ei, ea, prof)
    return h[TD], m.cls(torch.cat([h[TS], h[TD], TX], 1)).squeeze(1)


def train(m, steps=30):
    """이웃 거래 값으로만 풀리는 라벨(수취 계좌가 받은 거래의 첫 특성 평균 > 중앙값)로 몇 번 갱신. 마지막 기울기를 돌려준다."""
    recv = torch.stack([EA[EI[1] == d, 0].mean() for d in TD])
    y = (recv > recv.median()).float()
    opt = torch.optim.Adam(m.parameters(), 5e-3)
    for _ in range(steps):
        opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(run(m)[1], y).backward()
        opt.step()
    return {n: 0.0 if p.grad is None else float(p.grad.abs().max()) for n, p in m.named_parameters()}


CHANGE = {"거래 값 교체": dict(ea=EA.flip(0) * 3), "연결 섞기": dict(ei=torch.stack([EI[0].roll(7), EI[1]]))}


@pytest.mark.parametrize("trained", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_target_reacts_to_neighbour_change(kind, trained):
    """이웃 거래의 값이나 상대를 바꾸기 전후로 대상 임베딩 · 예측이 달라지는가."""
    for seed in range(3):
        m = make(kind, seed)
        if trained:
            train(m)
        m.eval()
        with torch.no_grad():
            h, s = run(m)
            for name, c in CHANGE.items():
                h2, s2 = run(m, **c)
                dh, ds = float((h2 - h).abs().max()), float((s2 - s).abs().max())
                if kind.startswith("const"):
                    assert dh < 1e-4 and ds < 1e-4, (name, dh, ds)          # 상수 노드: 이웃을 무엇으로 바꿔도 같다
                else:
                    assert dh > 1e-3 and ds > 1e-3, (name, dh, ds)


def test_constant_node_init_gives_one_embedding():
    """상수 초기값이면 이웃이 있는 계좌의 표현이 모두 같은 한 점이다. 저장소 gat_pyg 는 계좌마다 다르다."""
    with torch.no_grad():
        assert float(run(make("const_gat"))[0].std(0).max()) < 1e-5
        assert float(run(make("edgeinit"))[0].std(0).max()) > 1e-2


@pytest.mark.parametrize("kind", KINDS)
def test_profile_reaches_the_counterparty(kind):
    """이웃 계좌(송신)의 프로필만 바꿨을 때 수취 계좌 임베딩이 바뀌는 것은 프로필을 넣은 모델뿐이다. 간선을 막으면 전달되지 않는다."""
    m, p2 = make(kind).eval(), PROFILE.clone()
    p2[TS] += 2
    with torch.no_grad():
        d = float((run(m, prof=p2)[0] - run(m)[0]).abs().max())
        blocked = float((run(m, EI[:, :0], EA[:0], p2)[0] - run(m, EI[:, :0], EA[:0])[0]).abs().max())
    assert (d > 1e-3) is (kind == "profile") and blocked == 0


@pytest.mark.parametrize("kind", KINDS)
def test_neighbour_blocking(kind):
    """이웃 차단 대조. 상수 GAT 도 '이웃이 있다/없다'로는 변하므로, 차단 대조만으로는 이웃 내용을 쓴다고 말할 수 없다."""
    m = make(kind).eval()
    with torch.no_grad():
        h, b = run(m)[0], run(m, EI[:, :0], EA[:0])[0]
        assert float((h - b).abs().max()) > 1e-3
        b2 = run(m, EI[:, :0], EA[:0] * 2)[0]
    assert torch.equal(b, b2)


@pytest.mark.parametrize("kind", KINDS)
def test_gradients_and_updates(kind):
    """간선 인코더까지 기울기가 흐르고 값이 갱신되는가. 상수 GAT 는 간선 인코더의 기울기가 0 이다(잡음 수준)."""
    m = make(kind)
    name = "m.edge_enc.weight" if kind in ("edgeinit", "gine") else "edge_enc.weight"
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    first = train(m, 1)
    dead = kind.startswith("const")
    assert (first[name] < 1e-6) is dead, first[name]
    train(m, 20)
    moved = {n for n, p in m.named_parameters() if float((p - before[n]).abs().max()) > 1e-3}
    assert any(n.startswith(("cls", "m.cls")) for n in moved)
    if not dead:
        assert name in moved and any(".fwd." in f".{n}" for n in moved) and any(".rev." in f".{n}" for n in moved)
