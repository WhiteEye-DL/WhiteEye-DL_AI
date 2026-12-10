"""학습 표본 구성 — 음성 줄이기 · 양성 재표집 · 라벨 제한 실험용 마스크. (AI 초안)

모두 Train 구간에만 쓴다. Val 은 원래 분포 그대로 평가한다.
"""
from __future__ import annotations

import numpy as np


def hash_unit(tx_id: np.ndarray, seed: int = 42) -> np.ndarray:
    """tx_id → [0,1) 결정적 난수(데이터 순서 · 플랫폼과 무관). splitmix64."""
    with np.errstate(over="ignore"):
        x = np.asarray(tx_id, dtype=np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def negative_undersample(y: np.ndarray, tx_id: np.ndarray, rate: float, seed: int = 42) -> np.ndarray:
    """양성은 모두, 음성은 rate 비율만 남기는 행 인덱스. 남긴 음성의 가중치 보정은 하지 않는다(순위 평가)."""
    keep = (np.asarray(y) == 1) | (hash_unit(tx_id, seed) < rate)
    return np.flatnonzero(keep)


def positive_resample(y: np.ndarray, factor: float, seed: int = 42) -> np.ndarray:
    """양성을 factor 배로 복원 추출(중복 허용)한 행 인덱스. factor=1 이면 그대로."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(np.asarray(y) == 1)
    neg = np.flatnonzero(np.asarray(y) != 1)
    extra = rng.choice(pos, size=int(round(len(pos) * (factor - 1))), replace=True) if factor > 1 and len(pos) else []
    return np.sort(np.concatenate([neg, pos, np.asarray(extra, dtype=np.int64)]))


def label_limited_mask(y: np.ndarray, group_id: np.ndarray, known_frac: float, by: str = "group",
                       seed: int = 42) -> np.ndarray:
    """라벨을 일부만 안다고 가정한 실험용 마스크(1 = 라벨 앎, 0 = 모름 → 손실에서 제외).
    by='group': 그룹 단위로 숨김(같은 사건의 거래는 함께 숨김). 그룹 없는 양성은 거래 단위로 숨김.
    by='tx'   : 양성 거래 단위로 숨김.
    음성은 모두 '앎'. 숨긴 양성을 음성으로 바꾸지 않는다(라벨 값은 건드리지 않고 마스크만 반환)."""
    y = np.asarray(y).astype(bool)
    rng = np.random.default_rng(seed)
    mask = np.ones(len(y), dtype=np.float32)
    pos = np.flatnonzero(y)
    if by == "group":
        g = np.asarray(group_id, dtype=np.float64)
        gids = np.unique(g[pos][np.isfinite(g[pos]) & (g[pos] >= 0)])
        hide_g = set(rng.choice(gids, size=int(round(len(gids) * (1 - known_frac))), replace=False).tolist()) if len(gids) else set()
        ung = pos[~(np.isfinite(g[pos]) & (g[pos] >= 0))]
        hide_u = rng.choice(ung, size=int(round(len(ung) * (1 - known_frac))), replace=False) if len(ung) else []
        for i in pos:
            if np.isfinite(g[i]) and g[i] in hide_g:
                mask[i] = 0
        mask[np.asarray(hide_u, dtype=np.int64)] = 0
    elif by == "tx":
        hide = rng.choice(pos, size=int(round(len(pos) * (1 - known_frac))), replace=False)
        mask[hide] = 0
    else:
        raise ValueError(by)
    return mask
