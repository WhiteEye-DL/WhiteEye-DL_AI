"""정규화: 반드시 train 구간에서만 통계를 적합(fit)한다.

메모리: float64 로 통째 변환하지 않고 열(column) 단위로 통계를 구하고, 변환은 배치로 float32 출력에 직접 쓴다.
(이전 구현은 train 65만×76 행렬을 float64 로 3~4번 복사해 일시적으로 약 1.2GB 를 사용)
"""
from __future__ import annotations

import numpy as np


def _slog(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


class TrainOnlyScaler:
    """부호 보존 log1p 후 표준화. 결측은 train 중앙값(log 공간)으로 대체."""

    def fit(self, X_train: np.ndarray) -> "TrainOnlyScaler":
        d = X_train.shape[1]
        self.median_ = np.zeros(d, np.float32); self.mean_ = np.zeros(d, np.float32); self.std_ = np.ones(d, np.float32)
        for j in range(d):
            col = _slog(X_train[:, j].astype(np.float64))
            med = np.nanmedian(col) if np.isfinite(col).any() else 0.0
            col = np.where(np.isnan(col), med, col)
            sd = col.std()
            self.median_[j], self.mean_[j], self.std_[j] = med, col.mean(), sd if sd > 0 else 1.0
        return self

    def transform(self, X: np.ndarray, batch: int = 200_000) -> np.ndarray:
        out = np.empty(X.shape, np.float32)
        for i in range(0, len(X), batch):
            b = _slog(X[i:i + batch].astype(np.float32))
            b = np.where(np.isnan(b), self.median_, b)
            out[i:i + batch] = (b - self.mean_) / self.std_
        return out
