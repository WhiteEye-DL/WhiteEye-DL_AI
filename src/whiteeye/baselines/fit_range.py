"""정형 기준선의 변환 통계(정규화 · 범주 목록 · 결측 여부) 적합 범위.

DATA_SPEC §7 누수 방지 2번: 환율 · 범주 사전 · 정규화 통계는 학습일 9/2~5(day 1~4)에서만 구한다.
- 적합 행 = 학습에 쓰는 날짜 ∩ 9/2~5 의 **표본화 전 전체 행**. 9/1(이력 전용) · 9/6(내부 검증)은 넣지 않는다.
- 음성 표본화(train_neg_rate < 1)는 학습 행만 줄이고 통계에는 영향을 주지 않는다.
- 공통 조건 common_v1(학습 9/2~5, 음성 전체)은 학습 행 = 적합 행이라 이전 결과와 같다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from whiteeye.data.prepare import FIT_DAYS
from whiteeye.features.scaling import TrainOnlyScaler


def scaler_fit_rows(day: np.ndarray, train_mask: np.ndarray, fit_days: tuple[int, int] = FIT_DAYS) -> np.ndarray:
    """변환 통계를 적합할 행 번호(표본화 전). 학습 날짜와 적합 날짜가 겹치지 않으면 오류."""
    in_fit = (day >= fit_days[0]) & (day <= fit_days[1])
    rows = np.flatnonzero(train_mask & in_fit)
    if rows.size == 0:
        raise ValueError(f"학습 날짜와 적합 날짜 {list(fit_days)} 가 겹치지 않아 변환 통계를 구할 수 없음")
    return rows


@dataclass
class FitStats:
    """전체 특성 열의 적합 결과. 특성 묶음별로는 열 번호로 잘라 쓴다(열마다 독립 통계라 결과가 같다)."""
    scaler: TrainOnlyScaler
    vocab: dict[str, np.ndarray]      # 범주 열: 적합 행에 나온 값
    has_nan: dict[str, bool]          # 열별 결측 존재 여부(적합 행 기준)
    days: list[int]                   # 실제로 쓴 날짜 [처음, 끝]
    n_rows: int

    @classmethod
    def fit(cls, X: np.ndarray, cols: list[str], cat_cols, day: np.ndarray) -> "FitStats":
        vocab = {c: np.unique(X[:, j][~np.isnan(X[:, j])]) for j, c in enumerate(cols) if c in cat_cols}
        has_nan = {c: bool(np.isnan(X[:, j]).any()) for j, c in enumerate(cols)}
        return cls(TrainOnlyScaler().fit(X), vocab, has_nan, [int(day.min()), int(day.max())], len(X))

    def scaler_for(self, idx: list[int]) -> TrainOnlyScaler:
        sc = TrainOnlyScaler()
        sc.median_, sc.mean_, sc.std_ = self.scaler.median_[idx], self.scaler.mean_[idx], self.scaler.std_[idx]
        return sc
