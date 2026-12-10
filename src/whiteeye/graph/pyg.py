"""PyTorch Geometric 데이터 변환 (Colab/GPU 학습용).

그래프 표현: Node = 계좌, Edge = 개별 거래(다중 엣지 유지), Edge label = 거래 단위 자금세탁 여부.
라벨은 y 에만 담기며 edge_attr 에는 절대 포함하지 않는다.

두 가지 구성 방식
 - 'snapshot'  : 날짜 d 대상 거래 ← d 이전 거래로 만든 그래프(본 프로젝트 기본, 누수 보수적)
 - 'multignn'  : Multi-GNN 방식(train 그래프=train 거래, val 그래프=train+val, test 그래프=전체).
                 같은 구간 내 이후 거래가 메시지 전달에 포함됨 → 선행연구 재현·비교용으로만 사용.
"""
from __future__ import annotations

import numpy as np
import polars as pl


def to_pyg(df: pl.DataFrame, edge_cols: list[str], n_nodes: int | None = None):
    """df: tx_id 정렬, src/dst(정수), is_laundering, split, day, t + edge_cols(이미 정규화된 값)."""
    import torch
    from torch_geometric.data import Data

    src = torch.from_numpy(df["src"].to_numpy().astype(np.int64))
    dst = torch.from_numpy(df["dst"].to_numpy().astype(np.int64))
    n = n_nodes or int(max(src.max(), dst.max())) + 1
    data = Data(
        x=torch.ones(n, 1),
        edge_index=torch.stack([src, dst]),
        edge_attr=torch.from_numpy(df.select(edge_cols).to_numpy().astype(np.float32)),
        y=torch.from_numpy(df["is_laundering"].to_numpy().astype(np.float32)),
        edge_day=torch.from_numpy(df["day"].to_numpy().astype(np.int64)),
        edge_t=torch.from_numpy(df["t"].to_numpy().astype(np.int64)),
    )
    sp = df["split"].cast(pl.String).to_numpy()
    for s in ["train", "val", "test"]:
        setattr(data, f"{s}_mask", torch.from_numpy(sp == s))
    data.num_nodes = n
    return data


def snapshot_edges(data, day: int):
    """d 이전 거래만 포함한 메시지 전달용 엣지 마스크."""
    return data.edge_day < day


def multignn_message_mask(data, split: str):
    import torch

    if split == "train":
        return data.train_mask
    if split == "val":
        return data.train_mask | data.val_mask
    return torch.ones_like(data.train_mask)
