"""시간순(일 단위) 데이터 분할.

IBM Multi-GNN(data_loading.py)과 동일한 원리: 일별 거래 수를 누적하여
모든 (i, j) 일 경계 후보 중 목표 비율과의 '최대 상대오차'가 가장 작은 경계를 선택한다.
train = [0, i), val = [i, j), test = [j, last_full_day]. 그 이후(꼬리 구간)는 'tail'.
"""
from __future__ import annotations

import numpy as np


def find_day_split(daily_counts, ratios=(0.6, 0.2, 0.2)) -> tuple[int, int, float]:
    c = np.asarray(daily_counts, dtype=float)
    tot = c.sum()
    best = (None, None, np.inf)
    for i in range(1, len(c) - 1):
        for j in range(i + 1, len(c)):
            parts = np.array([c[:i].sum(), c[i:j].sum(), c[j:].sum()]) / tot
            err = np.max(np.abs(parts - np.asarray(ratios)) / np.asarray(ratios))
            if err < best[2]:
                best = (i, j, float(err))
    return best


def last_full_day(daily_counts, min_tx: int) -> int:
    """일 거래 수가 min_tx 이상인 마지막 날의 인덱스. 이후는 시뮬레이션 꼬리 구간."""
    idx = np.where(np.asarray(daily_counts) >= min_tx)[0]
    return int(idx.max())


def split_labels(day_idx: np.ndarray, i: int, j: int, last_day: int | None) -> np.ndarray:
    out = np.full(day_idx.shape, "test", dtype=object)
    out[day_idx < i] = "train"
    out[(day_idx >= i) & (day_idx < j)] = "val"
    if last_day is not None:
        out[day_idx > last_day] = "tail"
    return out
