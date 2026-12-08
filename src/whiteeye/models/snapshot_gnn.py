"""엣지(거래) 분류 GNN — 일 단위 스냅샷 방식(누수 방지 기본형).

- 날짜 d 의 대상 거래를 판단할 때 메시지 전달 그래프는 'd 이전 날짜의 관측 거래'만 사용한다.
  (Multi-GNN 은 분할 구간 내부의 이후 거래까지 그래프에 포함 → 구간 내 미래 정보가 섞일 수 있음. 본 구현은 보수적.)
- 다중 엣지 유지(같은 계좌쌍의 거래를 축약하지 않음). 엣지 특성: 해당 과거 거래의 정형 특성(라벨 제외).
- 정방향/역방향 메시지를 별도 GINEConv 로 학습(Multi-GNN 의 reverse message passing 과 유사).
- 분류기: [h_src, h_dst, 대상 거래 특성] → MLP → 로짓   (노드 분류가 아닌 엣지 분류)
"""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GINEConv


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class EdgeGNN(nn.Module):
    def __init__(self, edge_dim: int, target_dim: int, hidden: int = 64, layers: int = 2, node_in: int = 1):
        super().__init__()
        self.node_in = nn.Linear(node_in, hidden)
        self.edge_enc = nn.Linear(edge_dim, hidden)
        self.fwd = nn.ModuleList([GINEConv(_mlp(hidden, hidden, hidden), edge_dim=hidden) for _ in range(layers)])
        self.rev = nn.ModuleList([GINEConv(_mlp(hidden, hidden, hidden), edge_dim=hidden) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.cls = nn.Sequential(nn.Linear(2 * hidden + target_dim, hidden), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, 1))

    def embed(self, x, edge_index, edge_attr):
        h = self.node_in(x)
        if edge_index.numel() == 0:
            return h
        e = self.edge_enc(edge_attr)
        rev = edge_index.flip(0)
        for f, r, n in zip(self.fwd, self.rev, self.norm):
            h = n(h + torch.relu(f(h, edge_index, e) + r(h, rev, e)))
        return h

    def forward(self, x, edge_index, edge_attr, tgt_src, tgt_dst, tgt_x):
        h = self.embed(x, edge_index, edge_attr)
        return self.cls(torch.cat([h[tgt_src], h[tgt_dst], tgt_x], 1)).squeeze(1)
