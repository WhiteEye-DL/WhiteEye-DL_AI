"""불균형 손실 · 표본 가중치 — 같은 모델에서 손실만 바꿔 비교하기 위한 모듈. (AI 초안)

손실 (모두 로짓 입력, 표본 가중치 w 와 라벨 마스크 m 을 받는다)
  bce          : 기본 이진 교차 엔트로피
  weighted_bce : 양성 가중치 pos_weight (기본 = 음성 수 / 양성 수, 학습 표본 기준)
  focal        : Lin et al. 2017. alpha(양성 비중), gamma(쉬운 표본 억제)
표본 가중치
  group_size_weights : 큰 그룹(사건)이 손실을 독차지하지 않도록 양성 가중치 = 1 / size^power,
                       양성 평균 가중치가 1 이 되도록 정규화. 그룹 없는 양성은 ungrouped_policy 로 처리.
라벨 마스크 m (0 = 라벨 모름): 손실에서 빠진다. 숨긴 양성을 음성으로 바꾸지 않는다.
"""
from __future__ import annotations

import numpy as np

LOSSES = ("bce", "weighted_bce", "focal")


def group_size_weights(y: np.ndarray, group_size: np.ndarray, power: float = 1.0,
                       ungrouped_policy: str = "unit") -> np.ndarray:
    """group_size: 양성 거래의 그룹 크기(그룹 없으면 NaN 또는 0). 음성 가중치는 1.
    ungrouped_policy: unit(크기 1 취급) | median_group(그룹 크기 중앙값 취급) | exclude(가중치 0)."""
    y = np.asarray(y).astype(bool)
    gs = np.asarray(group_size, dtype=np.float64).copy()
    has = np.isfinite(gs) & (gs > 0)
    w = np.ones(len(y), dtype=np.float64)
    if ungrouped_policy == "unit":
        gs[~has] = 1.0
    elif ungrouped_policy == "median_group":
        gs[~has] = np.median(gs[has & y]) if (has & y).any() else 1.0
    elif ungrouped_policy != "exclude":
        raise ValueError(ungrouped_policy)
    pw = np.where(has | (ungrouped_policy != "exclude"), 1.0 / np.power(np.maximum(gs, 1.0), power), 0.0)
    w[y] = pw[y]
    m = w[y].mean() if y.any() else 1.0
    if m > 0:
        w[y] = w[y] / m
    return w.astype(np.float32)


def torch_loss(name: str, logits, target, weight=None, mask=None, pos_weight: float | None = None,
               alpha: float = 0.25, gamma: float = 2.0):
    """평균 손실(마스크된 표본 제외, 가중 평균). torch 텐서 입력."""
    import torch
    import torch.nn.functional as F
    w = torch.ones_like(target) if weight is None else weight
    if mask is not None:
        w = w * mask
    if name == "bce":
        l = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    elif name == "weighted_bce":
        pw = torch.tensor(pos_weight if pos_weight is not None else 1.0, dtype=logits.dtype, device=logits.device)
        l = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pw)
    elif name == "focal":
        ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p = torch.sigmoid(logits)
        pt = p * target + (1 - p) * (1 - target)
        at = alpha * target + (1 - alpha) * (1 - target)
        l = at * (1 - pt).pow(gamma) * ce
    else:
        raise ValueError(f"알 수 없는 손실 {name}")
    return (l * w).sum() / w.sum().clamp_min(1e-12)


def lgbm_focal_objective(alpha: float = 0.25, gamma: float = 2.0):
    """LightGBM 사용자 정의 목적함수(focal). 1차 도함수는 해석식(tests/test_losses.py 에서 수치 미분과 대조),
    2차 도함수는 양수를 보장하는 근사(BCE 헤시안 형태에 focal 계수를 곱함)."""
    def _obj(y_true, raw):
        p = 1.0 / (1.0 + np.exp(-raw))
        y = y_true
        at = np.where(y == 1, alpha, 1 - alpha)
        pt = np.where(y == 1, p, 1 - p)
        # y=1: dL/dz = α(1-p)^γ (γ p log p + p - 1),  y=0 은 부호만 반대(pt=1-p)
        g1 = at * (1 - pt) ** gamma * (gamma * pt * np.log(np.clip(pt, 1e-12, 1)) + pt - 1)
        grad = np.where(y == 1, g1, -g1)
        hess = np.maximum(at * (1 - pt) ** gamma * pt * (1 - pt) * (1 + gamma), 1e-6)
        return grad, hess
    return _obj
