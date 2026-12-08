"""일 단위 스냅샷 GNN 학습 루프 (DLProject scripts/gnn_feasibility.py 를 모듈로 정리 · Test 평가 제거).

날짜 d 의 대상 거래 점수 = EdgeGNN(메시지 그래프 = d 이전 날짜 거래, 대상 = d 날짜 거래)
  - 같은 날 거래는 메시지 그래프에 넣지 않는다(누수 보수적)
  - window_days 를 주면 최근 N일 거래만 메시지 그래프에 사용(GPU 메모리 절약)
  - 손실은 whiteeye.baselines.losses.torch_loss 와 같은 이름(bce · weighted_bce · focal)
체크포인트: 에폭마다 저장 → 세션이 끊겨도 같은 경로로 다시 부르면 이어서 학습.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from ..baselines.losses import torch_loss
from ..evaluate import ap_auc
from .snapshot_gnn import EdgeGNN


class SnapshotData:
    """numpy 입력 → 장치 텐서. src/dst 는 0..n_nodes-1 로 재색인된 정수."""

    def __init__(self, src, dst, day, y, x_target, x_edge, split, device):
        self.dev = torch.device(device)
        self.day = np.asarray(day)
        self.split = np.asarray(split).astype(str)
        self.y_np = np.asarray(y).astype(np.float32)
        nodes, inv = np.unique(np.concatenate([src, dst]), return_inverse=True)
        n = len(src)
        self.n_nodes = len(nodes)
        self.src = torch.from_numpy(inv[:n].astype(np.int64)).to(self.dev)
        self.dst = torch.from_numpy(inv[n:].astype(np.int64)).to(self.dev)
        self.xt = torch.from_numpy(np.asarray(x_target, np.float32)).to(self.dev)
        xe = np.concatenate([np.asarray(x_edge, np.float32), np.zeros((n, 1), np.float32)], 1)  # 마지막 열 = 경과일
        self.xe = torch.from_numpy(xe).to(self.dev)
        self.y = torch.from_numpy(self.y_np).to(self.dev)
        self.x0 = torch.ones(self.n_nodes, 1, device=self.dev)

    def snapshot(self, d: int, window_days: int | None = None):
        m_np = self.day < d
        if window_days:
            m_np &= self.day >= d - window_days
        m = torch.from_numpy(m_np).to(self.dev)
        ea = self.xe[m].clone()
        ea[:, -1] = torch.from_numpy((d - self.day[m_np]).astype(np.float32)).to(self.dev) / 10.0
        return torch.stack([self.src[m], self.dst[m]]), ea

    def targets(self, d: int):
        return torch.from_numpy(self.day == d).to(self.dev)


def gpu_peak_mb(dev) -> float | None:
    return torch.cuda.max_memory_allocated() / 2**20 if torch.device(dev).type == "cuda" else None


def train_snapshot_gnn(D: SnapshotData, cfg: dict, seed: int = 42, ckpt_path: str | None = None, log=print):
    torch.manual_seed(seed)
    model = EdgeGNN(D.xe.shape[1], D.xt.shape[1], cfg.get("hidden", 64), cfg.get("layers", 2)).to(D.dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3))
    tr = D.split == "train"
    pos_weight = float((tr.sum() - D.y_np[tr].sum()) / max(D.y_np[tr].sum(), 1))
    train_days = [int(d) for d in np.unique(D.day[tr]) if d > D.day.min()]   # 첫날은 과거 그래프 없음
    val_days = [int(d) for d in np.unique(D.day[D.split == "val"])]
    start, best, best_state, hist = 0, -1.0, None, []
    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=D.dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, best, best_state, hist = ck["epoch"] + 1, ck["best"], ck["best_state"], ck["hist"]
        log(f"  체크포인트에서 이어서: epoch {start}")
    win = cfg.get("window_days")
    for ep in range(start, cfg.get("epochs", 5)):
        model.train()
        t0 = time.perf_counter()
        for d in train_days:
            ei, ea = D.snapshot(d, win)
            m = D.targets(d)
            opt.zero_grad(set_to_none=True)
            logit = model(D.x0, ei, ea, D.src[m], D.dst[m], D.xt[m])
            loss = torch_loss(cfg.get("loss", "weighted_bce"), logit, D.y[m], pos_weight=pos_weight)
            loss.backward()
            opt.step()
        sec = time.perf_counter() - t0
        sv = predict_days(model, D, val_days, win)
        mv = D.split == "val"
        ap = ap_auc(D.y_np[mv], sv[mv])["average_precision"] or 0.0
        hist.append({"epoch": ep, "sec": round(sec, 3), "val_ap": ap, "gpu_peak_mb": gpu_peak_mb(D.dev)})
        log(f"  gnn epoch {ep}: {sec:.2f}s val AP {ap:.4f}")
        if ap > best:
            best, best_state = ap, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ckpt_path:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "best": best,
                        "best_state": best_state, "hist": hist}, ckpt_path)
    model.load_state_dict(best_state)
    model.history = hist
    return model


def predict_days(model, D: SnapshotData, days, window_days=None) -> np.ndarray:
    out = np.zeros(len(D.day), dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for d in days:
            ei, ea = D.snapshot(int(d), window_days)
            m = D.targets(int(d))
            out[D.day == d] = model(D.x0, ei, ea, D.src[m], D.dst[m], D.xt[m]).float().cpu().numpy()
    return out


def synthetic_graph(n_nodes=2000, n_edges=30000, n_days=8, pos_rate=0.01, seed=0):
    """스모크 테스트용 합성 거래망: 양성 거래는 작은 고리(cycle) 구조로 심는다."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.integers(0, n_days * 1440, n_edges))
    src = rng.integers(0, n_nodes, n_edges)
    dst = rng.integers(0, n_nodes, n_edges)
    y = np.zeros(n_edges, np.int8)
    ring = rng.choice(n_nodes, 40, replace=False)
    k = int(n_edges * pos_rate)
    idx = rng.choice(n_edges, k, replace=False)
    a = rng.integers(0, len(ring), k)
    src[idx], dst[idx], y[idx] = ring[a], ring[(a + 1) % len(ring)], 1
    day = t // 1440
    split = np.where(day < n_days * 0.6, "train", np.where(day < n_days * 0.8, "val", "test"))
    xt = np.c_[rng.normal(size=(n_edges, 6)), y * 0.3 + rng.normal(scale=1.0, size=n_edges)].astype(np.float32)
    xe = rng.normal(size=(n_edges, 4)).astype(np.float32)
    return dict(src=src, dst=dst, day=day, y=y, x_target=xt, x_edge=xe, split=split)
