"""GAT · PNA 임시 재현 — 명세 E3 모델군을 PyG 기본 층으로 바꿔 끼운 것. **전종문의 GAT · MEGA-PNA-lite 가 아니다.**

저장소 EdgeGNN(GINE)에서 합성곱 층만 교체한다. 엣지 인코더 · 정/역방향 층 · LayerNorm · 잔차 · 분류 헤드 · 은닉 크기 ·
층 수는 EdgeGNN 그대로다. 노드 초기값은 gat_pyg 만 다르다(GATEdgeInit 설명).
"""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv, PNAConv
from torch_geometric.nn.aggr import MeanAggregation
from torch_geometric.utils import scatter

from ..models.snapshot_gnn import EdgeGNN

MODELS = ("gine", "gine_mean", "gat_pyg", "pna_pyg")


def degree_hist(index, n_nodes: int) -> torch.Tensor:
    """PNA 정규화용 차수 분포. 간선이 없는 노드(차수 0)는 뺀다 — 넣으면 나중 날짜에만 나오는 계좌 수가 섞인다."""
    if index.numel() == 0:
        return torch.tensor([0, 1])
    h = torch.bincount(torch.bincount(index.cpu(), minlength=n_nodes))
    h[0] = 0
    return h


class GATEdgeInit(EdgeGNN):
    """PyG GATv2Conv 는 엣지 특성을 어텐션 가중치에만 쓰고 메시지 값에는 넣지 않는다. EdgeGNN 처럼 노드 초기값이 상수면
    모든 이웃의 값이 같고 가중치 합이 1 이라 엣지 정보가 전혀 전달되지 않는다(관계형 양성 대조에서 확인: 메시지 차단과 같은 값).
    그래서 노드 초기값에 그 계좌의 과거 수취 · 송금 엣지 인코딩 평균을 더한다. 같은 인과 그래프의 간선만 쓴다."""

    def embed(self, x, edge_index, edge_attr):
        h = self.node_in(x)
        if edge_index.numel() == 0:
            return h
        e = self.edge_enc(edge_attr)
        v = torch.relu(e)
        for i in (1, 0):
            h = h + scatter(v, edge_index[i], 0, dim_size=len(x), reduce="mean")
        rev = edge_index.flip(0)
        for f, r, n in zip(self.fwd, self.rev, self.norm):
            h = n(h + torch.relu(f(h, edge_index, e) + r(h, rev, e)))
        return h


def build_gnn(kind: str, edge_dim: int, target_dim: int, cfg: dict, train_graph=None, n_nodes: int = 0) -> EdgeGNN:
    """train_graph: 학습 마지막 날(day 4)의 메시지 그래프 edge_index. PNA 차수 정규화에만 쓴다."""
    h, L = cfg["hidden"], cfg["layers"]
    m = (GATEdgeInit if kind == "gat_pyg" else EdgeGNN)(edge_dim, target_dim, h, L)
    if kind == "gine":
        return m
    if kind == "gine_mean":
        # gine 과 같은 초기값에서 이웃 합만 평균으로 바꾼다(한 가지 변경). 날짜가 갈수록 과거 간선이 쌓여 합의 크기가 커지는 영향을 없앤다.
        # 대신 이웃 수(차수) 정보는 사라진다
        for c in (*m.fwd, *m.rev):
            c.aggr, c.aggr_module = "mean", MeanAggregation()
        return m
    if kind == "gat_pyg":
        k = cfg["gat"]["heads"]
        if h % k:
            raise ValueError("hidden 은 heads 로 나누어져야 함")
        # 자기 고리는 넣지 않는다(EdgeGNN 이 잔차로 자기 상태를 더함)
        def conv(_):
            return GATv2Conv(h, h // k, heads=k, edge_dim=h, add_self_loops=False)
    elif kind == "pna_pyg":
        p = cfg["pna"]
        none = torch.empty(0, dtype=torch.long)
        deg = [degree_hist(train_graph[i] if train_graph is not None else none, n_nodes) for i in (1, 0)]  # 정방향은 수취, 역방향은 송신

        def conv(rev):
            return PNAConv(h, h, p["aggregators"], p["scalers"], deg[rev], edge_dim=h, towers=p["towers"])
    else:
        raise ValueError(kind)
    m.fwd = nn.ModuleList([conv(0) for _ in range(L)])
    m.rev = nn.ModuleList([conv(1) for _ in range(L)])
    return m
