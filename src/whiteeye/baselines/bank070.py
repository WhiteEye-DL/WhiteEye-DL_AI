"""070 은행 고정 시야(A) 정형 모델 · 통제 실험의 공용 함수 — 임시 검증용(wk1212).

지표 계산은 `bank_view.evaluate_bank` 가 한다. 여기에는 학습 보조(조기 종료 지표, 통제용 열 묶음, 라벨 섞기,
단순 기준선 점수)와 불확실성(일별 층화 부트스트랩, 무작위 기준)만 둔다.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import hypergeom

LGBM_FIXED = {"num_leaves": 31, "min_child_samples": 100, "reg_lambda": 10, "n_estimators": 600,
              "early_stopping_rounds": 80, "learning_rate": 0.05, "subsample": 0.8, "subsample_freq": 1,
              "colsample_bytree": 0.8}
# configs/baselines.yaml I06b 와 같은 목록(관측 길이에 따라 커지는 누적 값)
CUM_COLS = ["src_out_cnt", "src_out_amt_sum", "src_out_cnt_10080m", "src_in_cnt", "src_in_amt_sum", "src_out_uniq",
            "src_in_uniq", "src_any_cnt", "src_age", "dst_out_cnt", "dst_out_amt_sum", "dst_in_cnt", "dst_in_amt_sum",
            "dst_in_cnt_10080m", "dst_out_uniq", "dst_in_uniq", "dst_any_cnt", "dst_age", "pair_cnt", "pair_rev_cnt"]
TIME_COLS = ["hour", "weekday"]
FORMAT_COLS = ["payment_format_code"]
N_JOBS = 3          # 다른 작업과 CPU 를 나눠 쓴다. deterministic + row-wise 라 스레드 수가 바뀌어도 같은 결과


def src_identity_cols(cols) -> list[str]:
    """070 거래의 송신 계좌는 거의 모두 자기 계좌 15개라, 송신 쪽 열은 사실상 계좌 식별자가 된다."""
    return [c for c in cols if c.startswith(("src_", "snap_src_", "amt_vs_src_"))]


def dst_identity_cols(cols) -> list[str]:
    """070 시야는 수취 계좌마다 송신 계좌가 하나뿐인 별 모양이라, 수취 · 거래쌍 열이 수취 계좌를 사실상 식별한다."""
    return [c for c in cols if c.startswith(("dst_", "snap_dst_", "amt_vs_dst_", "pair_"))]


def column_sets(g: dict) -> dict[str, list[str]]:
    b, h, r, m = g["basic"], g["hist"], g["rel"], g.get("mask", [])
    return {"basic": list(b), "hist": b + h + m, "rel": b + h + r + m}


# ---------------------------------------------------------------------------- 학습
def train_lgbm(Xtr, ytr, Xho, yho, seed: int, names=None, scale_pos_weight=None, repo_stop: bool = False,
               categorical=None, params: dict | None = None):
    """조기 종료 기준 = 9/6 AP 하나(repo_stop=False).

    LightGBM sklearn 은 eval_metric 을 줘도 목적함수 기본 지표(binary_logloss)를 함께 감시해, 둘 중 하나만 정체해도
    멈춘다. repo_stop=True 는 저장소 `baselines.models.train_lgbm` 의 그 동작을 그대로 쓴다(비교용).
    """
    import lightgbm as lgb
    p = {**LGBM_FIXED, **(params or {})}
    n, es = p.pop("n_estimators"), p.pop("early_stopping_rounds")
    if scale_pos_weight is not None:
        p["scale_pos_weight"] = float(scale_pos_weight)
    if not repo_stop:
        p["metric"] = "average_precision"
    m = lgb.LGBMClassifier(n_estimators=n, random_state=seed, verbose=-1, n_jobs=N_JOBS, deterministic=True, force_row_wise=True, **p)
    m.fit(Xtr, ytr, eval_set=[(Xho, yho)], eval_metric="average_precision" if repo_stop else None,
          callbacks=[lgb.early_stopping(es, verbose=False)], feature_name=list(names) if names is not None else "auto",
          categorical_feature=categorical if categorical else "auto")
    return m


def permute_labels(y: np.ndarray, day: np.ndarray, seed: int) -> np.ndarray:
    """날짜 안에서만 라벨을 섞는다(일별 양성 수 유지)."""
    rng = np.random.default_rng(seed)
    out = np.array(y, copy=True)
    for d in np.unique(day):
        i = np.flatnonzero(day == d)
        out[i] = out[rng.permutation(i)]
    return out


# ---------------------------------------------------------------------------- 단순 기준선
def rate_table(key_tr: np.ndarray, ytr: np.ndarray, key: np.ndarray, prior_n: float = 0.0) -> np.ndarray:
    """학습 구간의 key 별 양성률(가산 평활: 전체 양성률 × prior_n). 학습에 없던 key 는 전체 양성률."""
    base = float(np.mean(ytr))
    u, inv = np.unique(key_tr, return_inverse=True)
    n, p = np.bincount(inv, minlength=len(u)), np.bincount(inv, weights=ytr, minlength=len(u))
    r = (p + base * prior_n) / (n + prior_n)
    j = np.clip(np.searchsorted(u, key), 0, len(u) - 1)
    return np.where(u[j] == key, r[j], base)


def signed_by_train(x_tr: np.ndarray, ytr: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, int]:
    """한 변수 점수. 큰 값 · 작은 값 중 어느 쪽이 의심인지는 학습일 AP 로 정한다."""
    from sklearn.metrics import average_precision_score as ap
    s = 1 if ap(ytr, x_tr) >= ap(ytr, -x_tr) else -1
    return s * x.astype(np.float64), s


# ---------------------------------------------------------------------------- 불확실성
class BootMetric:
    """한 점수의 AP(구간 전체) · 일별 상위 K 적중 수를 거래별 가중치(복원 추출 횟수)로 다시 계산한다.

    가중치가 모두 1 이면 evaluate_bank 값과 같다(테스트로 확인). 동점 규칙도 같다(AP 는 동점 한 덩어리, 상위 K 는 tx_id 순).
    """

    def __init__(self, y, score, day, tie, k: int = 500):
        s = np.asarray(score, np.float64)
        self.y, self.k = np.asarray(y, np.float64), k
        self.o = np.lexsort((tie, -s))
        so = s[self.o]
        self.ends = np.flatnonzero(np.r_[so[1:] != so[:-1], True])
        d = np.asarray(day)[self.o]
        self.od = [self.o[d == x] for x in np.unique(day)]
        self.yo = self.y[self.o]
        self.yd = [self.y[i] for i in self.od]

    def ap(self, w) -> float:
        wo = w[self.o].astype(np.float64)
        tp, n = np.cumsum(wo * self.yo)[self.ends], np.cumsum(wo)[self.ends]
        if tp[-1] == 0:
            return float("nan")
        return float(np.sum(np.diff(tp, prepend=0.0) * tp / np.maximum(n, 1)) / tp[-1])

    def hits(self, w) -> float:
        h = 0.0
        for i, y in zip(self.od, self.yd):
            wi = w[i].astype(np.int64)
            c = np.cumsum(wi)
            m = int(np.searchsorted(c, self.k)) + 1     # 누적이 K 에 닿는 곳까지만 본다
            take = np.clip(self.k - (c[:m] - wi[:m]), 0, wi[:m])
            h += float(np.dot(take, y[:m]))
        return h


def day_bootstrap_weights(day: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """날짜마다 그날 거래 수만큼 복원 추출한 횟수. (n_boot, n) uint8."""
    rng = np.random.default_rng(seed)
    w = np.zeros((n_boot, len(day)), np.uint8)
    for d in np.unique(day):
        i = np.flatnonzero(day == d)
        for b in range(n_boot):
            w[b, i] = np.bincount(rng.integers(0, len(i), len(i)), minlength=len(i)).astype(np.uint8)
    return w


def random_hits_dist(n_pos: list[tuple[int, int]], k: int) -> np.ndarray:
    """무작위 순위의 일별 상위 K 적중 합 확률분포. n_pos = [(그날 후보 수, 양성 수), ...]."""
    dist = np.array([1.0])
    for n, p in n_pos:
        dist = np.convolve(dist, hypergeom.pmf(np.arange(p + 1), n, p, min(k, n)))
    return dist


def random_ap_sims(n: int, p: int, n_sim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty(n_sim)
    i = np.arange(1, p + 1)
    for j in range(n_sim):
        out[j] = np.mean(i / (np.sort(rng.choice(n, p, replace=False)) + 1))
    return out


def expected_hits_random_ties(y, score, day, k: int) -> float:
    """동점 거래를 무작위로 뽑는다고 할 때 일별 상위 K 적중의 기댓값(점수 종류가 몇 개뿐인 기준선용)."""
    y, s, day, tot = np.asarray(y), np.asarray(score), np.asarray(day), 0.0
    for d in np.unique(day):
        m, left = day == d, k
        for v in np.unique(s[m])[::-1]:
            g = m & (s == v)
            n = int(g.sum())
            t = min(left, n)
            tot += t * float(y[g].mean())
            left -= t
            if left <= 0:
                break
    return tot
