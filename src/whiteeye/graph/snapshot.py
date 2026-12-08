"""일 단위 스냅샷 그래프 특성 (D-1 기준, 누수 방지).

날짜 d 의 거래에 대해, d 이전(< d) 날짜의 거래만으로 만든 방향성 다중 그래프에서
송신/수신 계좌의 구조 특성을 계산한다. 같은 날 앞선 거래는 포함하지 않는다(보수적;
당일 내 동향은 history.py 의 엄격-이전 롤링 특성이 담당).

특성: in/out 고유 이웃 수, in/out 거래 건수(가중 차수), 약연결요소 크기,
      상호거래(reciprocal) 이웃 비율, 이웃 평균 차수, PageRank.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

SNAP_COLS = ["in_deg", "out_deg", "in_w", "out_w", "wcc_size", "recip_ratio", "nbr_mean_deg", "pagerank"]


def _pagerank(A: sp.csr_matrix, it: int = 20, d: float = 0.85) -> np.ndarray:
    n = A.shape[0]
    outw = np.asarray(A.sum(1)).ravel()
    inv = np.divide(1.0, outw, out=np.zeros_like(outw, dtype=float), where=outw > 0)
    P = sp.diags(inv) @ A  # row-stochastic
    PT = P.T.tocsr()
    r = np.full(n, 1.0 / n)
    dangling = outw == 0
    for _ in range(it):
        r = d * (PT @ r + r[dangling].sum() / n) + (1 - d) / n
    return r * n  # 평균 1 로 스케일


def snapshot_stats(src: np.ndarray, dst: np.ndarray, n: int) -> dict[str, np.ndarray]:
    W = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n))
    W.sum_duplicates()
    B = W.copy(); B.data[:] = 1.0
    out_deg = np.asarray(B.sum(1)).ravel(); in_deg = np.asarray(B.sum(0)).ravel()
    out_w = np.asarray(W.sum(1)).ravel(); in_w = np.asarray(W.sum(0)).ravel()
    _, lab = connected_components(B, directed=True, connection="weak")
    comp_size = np.bincount(lab)[lab].astype(np.float32)
    recip = np.asarray(B.multiply(B.T).sum(1)).ravel()
    U = ((B + B.T) > 0).astype(np.float32)
    deg_u = np.asarray(U.sum(1)).ravel()
    nbr_mean = np.divide(U @ deg_u, deg_u, out=np.zeros_like(deg_u), where=deg_u > 0)
    has = (in_deg + out_deg) > 0
    return {
        "in_deg": in_deg, "out_deg": out_deg, "in_w": in_w, "out_w": out_w,
        "wcc_size": np.where(has, comp_size, 0),
        "recip_ratio": np.divide(recip, out_deg, out=np.zeros_like(out_deg), where=out_deg > 0),
        "nbr_mean_deg": nbr_mean, "pagerank": np.where(has, _pagerank(W), 0),
    }


def compute_snapshot_features(tx: pl.DataFrame, n_nodes: int) -> pl.DataFrame:
    """tx: tx_id, day, src, dst → tx_id + snap_src_* + snap_dst_* (첫날은 이전 그래프가 없어 0)."""
    days = sorted(tx["day"].unique().to_list())
    parts = []
    for d in days:
        cur = tx.filter(pl.col("day") == d).select(["tx_id", "src", "dst"])
        prev = tx.filter(pl.col("day") < d)
        if prev.height == 0:
            st = {c: np.zeros(n_nodes, dtype=np.float32) for c in SNAP_COLS}
        else:
            st = snapshot_stats(prev["src"].to_numpy(), prev["dst"].to_numpy(), n_nodes)
        s, t = cur["src"].to_numpy(), cur["dst"].to_numpy()
        cols = {"tx_id": cur["tx_id"]}
        for c in SNAP_COLS:
            cols[f"snap_src_{c}"] = st[c][s].astype(np.float32)
            cols[f"snap_dst_{c}"] = st[c][t].astype(np.float32)
        parts.append(pl.DataFrame(cols))
    return pl.concat(parts)
