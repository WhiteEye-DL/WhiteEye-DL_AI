"""공통 평가 코드 — 모든 모델을 같은 라벨 · 같은 분할 · 같은 정의로 잰다. (AI 초안, 팀 합의 전)

입력
  frame : polars DataFrame. 필수 컬럼 tx_id, day, is_laundering
          선택 컬럼 src, dst(계좌 단위 평가), group_id · pattern_type · group_size(그룹 평가),
                    first_seen_group(처음 보는 그룹), configs/eval.yaml breakdowns 컬럼(FP/FN 분해)
  score : frame 과 같은 순서의 원점수(raw score) 1차원 배열. 클수록 의심.

정의
  - 순위: 점수 내림차순, 같은 점수면 tx_id 오름차순(계좌 단위면 계좌 번호 오름차순). 결정적.
  - AP: sklearn.metrics.average_precision_score 와 같음(계단식). 같은 점수는 한 덩어리로 취급되므로
        동점 처리 규칙의 영향을 받지 않는다. 'PR-AUC' 로 보고할 때 이 값.
  - Precision@K / Recall@K
        daily  : 하루마다 상위 min(K, 그날 거래 수)건 조사. precision = 전체 적중/전체 조사, recall = 전체 적중/전체 양성
        global : 구간 전체 상위 K건 조사
  - F1: Val 에서 F1 이 최대가 되는 점수 임계값을 정해 적용(threshold 인자로 다른 구간에 고정 적용 가능)
  - 목표 재현율 조사량
        global : 전체 순위에서 목표 재현율에 닿는 최소 조사 건수
        daily  : 하루 K 를 몇으로 해야 구간 재현율이 목표에 닿는지(최소 K)
  - 일별 성능: 날짜마다 거래 수 · 양성 수 · 적중 · precision · recall · AP
보조 지표
  - 패턴 유형별 재현율, 그룹 발견율(전체 · 크기 구간별 · 처음 보는 그룹), 그룹 없는 양성 재현율
  - 거래 유형별 FP/FN, 계좌 단위 평가, 모델 간 미탐 중복(miss_overlap), 학습 · 추론 시간(전달받은 값 기록)
Accuracy 는 계산하지 않는다(양성 약 0.1%).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

UNGROUPED = "UNGROUPED"


# ---------------------------------------------------------------------------- 설정
@dataclass
class EvalConfig:
    unit: str = "transaction"
    budget_mode: str = "daily"
    k_default: int = 500
    k_list: list = field(default_factory=lambda: [50, 100, 300, 500, 1000])
    target_recalls: list = field(default_factory=lambda: [0.3, 0.5, 0.7])
    account_side: str = "src"
    account_agg: str = "max"
    size_bins: list = field(default_factory=lambda: [1, 3, 6, 12, 1_000_000])
    breakdowns: list = field(default_factory=lambda: ["payment_format", "cross_currency", "same_bank"])
    eval_splits: list = field(default_factory=lambda: ["val"])
    test_locked: bool = True

    @classmethod
    def from_yaml(cls, d: dict) -> "EvalConfig":
        return cls(unit=d.get("unit", "transaction"), budget_mode=d.get("budget_mode", "daily"),
                   k_default=int(d.get("k_default", 500)), k_list=list(d.get("k_list", [100, 300, 500, 1000])),
                   target_recalls=list(d.get("target_recalls", [0.3, 0.5, 0.7])),
                   account_side=d.get("account", {}).get("side", "src"),
                   account_agg=d.get("account", {}).get("agg", "max"),
                   size_bins=list(d.get("groups", {}).get("size_bins", [1, 3, 6, 12, 1_000_000])),
                   breakdowns=list(d.get("breakdowns", [])),
                   eval_splits=list(d.get("splits", {}).get("eval", ["val"])),
                   test_locked=bool(d.get("splits", {}).get("test_locked", True)))

    @property
    def ks(self) -> list[int]:
        return sorted(set(int(k) for k in [*self.k_list, self.k_default]))


def load_eval_config() -> EvalConfig:
    from .utils import load_config
    return EvalConfig.from_yaml(load_config("eval"))


# ---------------------------------------------------------------------------- 순위 · 선택
def rank_order(score, tie) -> np.ndarray:
    """점수 내림차순, 동점이면 tie 오름차순으로 정렬한 인덱스."""
    s = np.asarray(score, dtype=np.float64)
    if np.isnan(s).any():
        raise ValueError("점수에 NaN 이 있음")
    return np.lexsort((np.asarray(tie), -s))


def selected_mask(score, tie, day, k: int, mode: str = "daily") -> np.ndarray:
    """조사 대상으로 뽑힌 거래 = True. daily 면 날짜마다 상위 K, global 이면 전체 상위 K."""
    n = len(score)
    sel = np.zeros(n, dtype=bool)
    if mode == "global":
        sel[rank_order(score, tie)[:k]] = True
        return sel
    day = np.asarray(day)
    order = rank_order(score, tie)
    # 전체 순위를 날짜별로 안정 정렬 → 각 날짜 안에서 점수 순서 유지
    d_sorted = day[order]
    o2 = np.argsort(d_sorted, kind="stable")
    idx = order[o2]
    d2 = d_sorted[o2]
    starts = np.r_[0, np.flatnonzero(np.diff(d2)) + 1]
    pos_in_day = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n]))
    sel[idx[pos_in_day < k]] = True
    return sel


# ---------------------------------------------------------------------------- 필수 지표
def ap_auc(y, s) -> dict:
    y = np.asarray(y).astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return {"average_precision": None, "roc_auc": None}
    return {"average_precision": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s))}


def at_k(y, sel) -> dict:
    y = np.asarray(y).astype(bool)
    hits, rev, P = int((y & sel).sum()), int(sel.sum()), int(y.sum())
    return {"reviewed": rev, "hits": hits,
            "precision": hits / rev if rev else None, "recall": hits / P if P else None}


def tie_sensitivity(y, score, day, k) -> dict:
    """점수 동점에서 균등 추첨의 기대 적중과 가능한 범위를 계산한다."""
    y, score, day = np.asarray(y, dtype=bool), np.asarray(score), np.asarray(day)
    expected, random_expected = 0., 0.
    lowest = highest = 0
    for value in np.unique(day):
        in_day = day == value
        labels, scores = y[in_day], score[in_day]
        budget = min(k, len(scores))
        if budget == 0:
            continue
        cutoff = np.partition(scores, len(scores) - budget)[-budget]
        above, tied = scores > cutoff, scores == cutoff
        fixed = int(labels[above].sum())
        remaining = budget - int(above.sum())
        n_tied, tied_hits = int(tied.sum()), int(labels[tied].sum())
        expected += fixed + remaining * tied_hits / n_tied
        random_expected += budget * int(labels.sum()) / len(labels)
        lowest += fixed + max(0, remaining - (n_tied - tied_hits))
        highest += fixed + min(remaining, tied_hits)
    positive = int(y.sum())
    return {"expected_hits": expected, "min_hits": lowest, "max_hits": highest,
            "expected_recall": expected / positive if positive else None,
            "random_expected_hits": random_expected, "affected": lowest != highest}


def best_f1_threshold(y, s) -> float:
    """F1 최대 임계값(score >= thr 를 경보로). 같은 점수는 한꺼번에 포함/제외."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    o = np.argsort(-s, kind="stable")
    ys, ss = y[o], s[o]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    last = np.r_[ss[1:] != ss[:-1], True]       # 같은 점수 덩어리의 끝에서만 자를 수 있음
    P = ys.sum()
    if P == 0:
        return float("inf")
    prec = tp / (tp + fp)
    rec = tp / P
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    f1 = np.where(last, f1, -1)
    return float(ss[int(np.argmax(f1))])


def threshold_metrics(y, s, thr: float) -> dict:
    y = np.asarray(y).astype(bool)
    p = np.asarray(s) >= thr
    tp, fp, fn = int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"threshold": float(thr), "tp": tp, "fp": fp, "fn": fn, "alerts": tp + fp,
            "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def reviews_for_recall_global(y, s, tie, targets) -> dict:
    y = np.asarray(y).astype(int)
    P = y.sum()
    cum = np.cumsum(y[rank_order(s, tie)])
    out = {}
    for r in targets:
        need = int(np.ceil(r * P))
        i = int(np.searchsorted(cum, need)) if P else len(y)
        out[str(r)] = i + 1 if P and i < len(y) else None
    return out


def daily_k_for_recall(y, s, tie, day, targets) -> dict:
    """하루 K 를 몇으로 해야 구간 전체 재현율이 목표에 닿는지. 날짜마다 양성의 '그날 안 순위'를 구해 계산."""
    y = np.asarray(y).astype(bool)
    day = np.asarray(day)
    P = int(y.sum())
    if P == 0:
        return {str(r): None for r in targets}
    order = rank_order(s, tie)
    d_sorted = day[order]
    o2 = np.argsort(d_sorted, kind="stable")
    idx, d2 = order[o2], d_sorted[o2]
    n = len(y)
    starts = np.r_[0, np.flatnonzero(np.diff(d2)) + 1]
    rank_in_day = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n])) + 1
    pos_ranks = np.sort(rank_in_day[y[idx]])   # 양성마다 '그날 K 가 이 값 이상이면 잡힘'
    out = {}
    for r in targets:
        need = int(np.ceil(r * P))
        out[str(r)] = int(pos_ranks[need - 1])
    return out


def daily_table(y, s, tie, day, k: int) -> pl.DataFrame:
    sel = selected_mask(s, tie, day, k, "daily")
    y = np.asarray(y).astype(int)
    rows = []
    for d in np.unique(day):
        m = np.asarray(day) == d
        P = int(y[m].sum())
        h = int((y[m].astype(bool) & sel[m]).sum())
        rev = int(sel[m].sum())
        rows.append({"day": int(d), "n": int(m.sum()), "pos": P, "reviewed": rev, "hits": h,
                     "precision": h / rev if rev else None, "recall": h / P if P else None,
                     "ap": ap_auc(y[m], np.asarray(s)[m])["average_precision"]})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------------------- 보조 지표
def _size_bin_labels(bins):
    return [f"[{bins[i]},{bins[i + 1]})" if bins[i + 1] < 1_000_000 else f"[{bins[i]},+)" for i in range(len(bins) - 1)]


def group_metrics(frame: pl.DataFrame, sel: np.ndarray, size_bins) -> dict:
    """그룹(패턴 사건) 단위 발견율 · 패턴 유형별 재현율. 양성 거래만 대상."""
    if "group_id" not in frame.columns:
        return {}
    y = frame["is_laundering"].to_numpy().astype(bool)
    df = frame.select(
        pl.col("group_id").fill_null(-1),
        pl.col("pattern_type").fill_null(UNGROUPED) if "pattern_type" in frame.columns else pl.lit(UNGROUPED).alias("pattern_type"),
        pl.col("group_size").fill_null(1) if "group_size" in frame.columns else pl.lit(1).alias("group_size"),
        pl.col("first_seen_group").fill_null(False) if "first_seen_group" in frame.columns else pl.lit(False).alias("first_seen_group"),
    ).with_columns(pl.Series("y", y), pl.Series("sel", sel))
    pos = df.filter(pl.col("y"))
    out = {}
    # 패턴 유형별 재현율(거래 단위)
    out["recall_by_pattern_type"] = (pos.group_by("pattern_type")
                                     .agg(pl.len().alias("pos"), pl.col("sel").sum().alias("hits"))
                                     .with_columns((pl.col("hits") / pl.col("pos")).alias("recall"))
                                     .sort("pattern_type").to_dicts())
    # 그룹 단위 발견율: 이 구간에 들어온 그룹의 거래(양성 · 음성 모두) 중 1건이라도 선택되면 발견
    g = (df.filter(pl.col("group_id") >= 0)
         .group_by("group_id")
         .agg(pl.col("pattern_type").first(), pl.col("group_size").first(), pl.col("first_seen_group").first(),
              pl.col("sel").any().alias("found"), pl.len().alias("n_in_split")))
    labels = _size_bin_labels(size_bins)
    # polars 버전마다 cut API 가 달라 numpy 로 구간 번호를 구한다(Colab · Kaggle 호환)
    b = np.clip(np.digitize(g["group_size"].to_numpy(), size_bins[1:-1], right=False), 0, len(labels) - 1)
    g = g.with_columns(pl.Series("size_bin", [labels[i] for i in b], dtype=pl.String))
    out["n_groups"] = g.height
    out["group_discovery_rate"] = float(g["found"].mean()) if g.height else None
    out["discovery_by_size_bin"] = (g.group_by("size_bin").agg(pl.len().alias("groups"), pl.col("found").sum().alias("found"))
                                    .with_columns((pl.col("found") / pl.col("groups")).alias("rate"))
                                    .sort("size_bin").to_dicts())
    out["discovery_by_pattern_type"] = (g.group_by("pattern_type").agg(pl.len().alias("groups"), pl.col("found").sum().alias("found"))
                                        .with_columns((pl.col("found") / pl.col("groups")).alias("rate"))
                                        .sort("pattern_type").to_dicts())
    fs = g.filter(pl.col("first_seen_group"))
    out["first_seen_groups"] = {"groups": fs.height, "found": int(fs["found"].sum()) if fs.height else 0,
                                "rate": float(fs["found"].mean()) if fs.height else None}
    ug = pos.filter(pl.col("group_id") < 0)
    out["ungrouped_positives"] = {"pos": ug.height, "hits": int(ug["sel"].sum()) if ug.height else 0,
                                  "recall": float(ug["sel"].mean()) if ug.height else None}
    return out


def fp_fn_breakdown(frame: pl.DataFrame, sel: np.ndarray, cols) -> dict:
    """속성 값별: 선택된 음성(FP) · 놓친 양성(FN) 건수와 비율."""
    y = frame["is_laundering"].to_numpy().astype(bool)
    out = {}
    for c in cols:
        if c not in frame.columns:
            continue
        df = pl.DataFrame({"v": frame[c].cast(pl.String), "y": y, "sel": sel})
        out[c] = (df.group_by("v").agg(
            pl.len().alias("n"), pl.col("y").sum().alias("pos"),
            (pl.col("sel") & ~pl.col("y")).sum().alias("fp"),
            (~pl.col("sel") & pl.col("y")).sum().alias("fn"),
            (pl.col("sel") & pl.col("y")).sum().alias("tp"))
            .with_columns(pl.when(pl.col("pos") > 0).then(pl.col("tp") / pl.col("pos"))
                          .otherwise(None).alias("recall"))
            .sort("n", descending=True).to_dicts())
    return out


def account_frame(frame: pl.DataFrame, score: np.ndarray, side: str = "src", agg: str = "max") -> pl.DataFrame:
    """거래 점수 → 계좌 점수. 반환: account, day(첫 등장일), score, y."""
    base = frame.select("tx_id", "day", "is_laundering", "src", "dst").with_columns(pl.Series("score", score))
    sides = ["src", "dst"] if side == "both" else [side]
    parts = [base.select(pl.col(s).alias("account"), "day", "is_laundering", "score") for s in sides]
    a = pl.concat(parts)
    f = {"max": pl.col("score").max(), "mean": pl.col("score").mean(), "sum": pl.col("score").sum()}[agg]
    return (a.group_by("account").agg(f.alias("score"), pl.col("is_laundering").max().alias("y"),
                                      pl.col("day").min().alias("day"))
            .sort("account"))


def account_metrics(frame: pl.DataFrame, score: np.ndarray, cfg: EvalConfig) -> dict:
    if not {"src", "dst"} <= set(frame.columns):
        return {}
    a = account_frame(frame, score, cfg.account_side, cfg.account_agg)
    y, s, tie = a["y"].to_numpy(), a["score"].to_numpy(), a["account"].to_numpy()
    out = {"n_accounts": a.height, "n_pos_accounts": int(y.sum()), "side": cfg.account_side, "agg": cfg.account_agg,
           **ap_auc(y, s)}
    out["global_at_k"] = {str(k): at_k(y, selected_mask(s, tie, None, k, "global")) for k in cfg.ks}
    return out


def miss_overlap(frame: pl.DataFrame, scores: dict[str, np.ndarray], k: int, mode: str = "daily") -> dict:
    """모델별로 놓친 양성 거래 집합을 비교. 모두 놓친 양성 = 어떤 모델로도 못 잡는 구간."""
    y = frame["is_laundering"].to_numpy().astype(bool)
    tie, day = frame["tx_id"].to_numpy(), frame["day"].to_numpy()
    miss = {m: (~selected_mask(s, tie, day, k, mode)) & y for m, s in scores.items()}
    names = list(miss)
    all_miss = np.logical_and.reduce([miss[m] for m in names]) if names else np.zeros_like(y)
    out = {"k": k, "mode": mode, "pos": int(y.sum()), "missed": {m: int(v.sum()) for m, v in miss.items()},
           "missed_by_all": int(all_miss.sum()), "pairwise": []}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = int((miss[a] & miss[b]).sum())
            uni = int((miss[a] | miss[b]).sum())
            out["pairwise"].append({"a": a, "b": b, "both_missed": inter, "only_a_missed": int((miss[a] & ~miss[b]).sum()),
                                    "only_b_missed": int((miss[b] & ~miss[a]).sum()),
                                    "jaccard": inter / uni if uni else None})
    return out


# ---------------------------------------------------------------------------- 묶음 평가
def check_inputs(frame: pl.DataFrame, score) -> np.ndarray:
    need = {"tx_id", "day", "is_laundering"}
    if not need <= set(frame.columns):
        raise ValueError(f"frame 에 {sorted(need - set(frame.columns))} 컬럼이 없음")
    s = np.asarray(score, dtype=np.float64)
    if s.shape != (frame.height,):
        raise ValueError(f"점수 길이 {s.shape} ≠ 거래 수 {frame.height}")
    if np.isnan(s).any() or np.isinf(s).any():
        raise ValueError("점수에 NaN/inf 가 있음")
    if frame["tx_id"].n_unique() != frame.height:
        raise ValueError("tx_id 중복")
    return s


def evaluate(frame: pl.DataFrame, score, cfg: EvalConfig | None = None, threshold: float | None = None,
             timing: dict | None = None, meta: dict | None = None) -> dict:
    """한 구간(예: val)에 대한 표준 지표. threshold 를 주지 않으면 같은 구간에서 F1 최대 임계값을 구해 쓴다
    (val 보고용). 다른 구간에 쓸 때는 반드시 val 에서 구한 값을 넘긴다."""
    cfg = cfg or EvalConfig()
    s = check_inputs(frame, score)
    y = frame["is_laundering"].to_numpy().astype(int)
    tie, day = frame["tx_id"].to_numpy(), frame["day"].to_numpy()
    out = {"meta": meta or {}, "n": int(len(y)), "pos": int(y.sum()), "days": int(len(np.unique(day))),
           "unit": cfg.unit, "budget_mode": cfg.budget_mode, "k_default": cfg.k_default}
    out.update(ap_auc(y, s))
    out["at_k"] = {}
    out["daily_tie_sensitivity"] = {}
    for k in cfg.ks:
        out["at_k"][str(k)] = {"daily": at_k(y, selected_mask(s, tie, day, k, "daily")),
                               "global": at_k(y, selected_mask(s, tie, day, k, "global"))}
        out["daily_tie_sensitivity"][str(k)] = tie_sensitivity(y, s, day, k)
    thr_src = "given" if threshold is not None else "best_f1_on_this_split"
    thr = threshold if threshold is not None else best_f1_threshold(y, s)
    out["f1"] = {**threshold_metrics(y, s, thr), "threshold_source": thr_src}
    out["reviews_for_recall"] = {"global_reviews": reviews_for_recall_global(y, s, tie, cfg.target_recalls),
                                 "daily_k_needed": daily_k_for_recall(y, s, tie, day, cfg.target_recalls)}
    out["daily"] = daily_table(y, s, tie, day, cfg.k_default).to_dicts()
    sel = selected_mask(s, tie, day, cfg.k_default, cfg.budget_mode)
    out["groups"] = group_metrics(frame, sel, cfg.size_bins)
    out["fp_fn_breakdown"] = fp_fn_breakdown(frame, sel, cfg.breakdowns)
    out["account"] = account_metrics(frame, s, cfg)
    out["timing"] = timing or {}
    out["headline"] = {"AP": out["average_precision"],
                       f"P@{cfg.k_default}_{cfg.budget_mode}": out["at_k"][str(cfg.k_default)][cfg.budget_mode]["precision"],
                       f"R@{cfg.k_default}_{cfg.budget_mode}": out["at_k"][str(cfg.k_default)][cfg.budget_mode]["recall"],
                       "F1": out["f1"]["f1"]}
    return out


def to_markdown(rep: dict, title: str = "") -> str:
    k = rep["k_default"]
    lines = [f"### {title}".rstrip(), "",
             f"- 거래 {rep['n']:,}건 · 양성 {rep['pos']:,}건 · {rep['days']}일 · 단위 {rep['unit']}",
             f"- AP {_f(rep['average_precision'])} · ROC-AUC {_f(rep['roc_auc'])}",
             f"- F1 {_f(rep['f1']['f1'])} (임계값 {rep['f1']['threshold_source']}, 경보 {rep['f1']['alerts']:,}건)", "",
             "| K | 일별 P@K | 일별 R@K | 전체 P@K | 전체 R@K |", "|---:|---:|---:|---:|---:|"]
    for kk, v in rep["at_k"].items():
        lines.append(f"| {kk} | {_f(v['daily']['precision'])} | {_f(v['daily']['recall'])} | "
                     f"{_f(v['global']['precision'])} | {_f(v['global']['recall'])} |")
    rr = rep["reviews_for_recall"]
    lines += ["", "목표 재현율 조사량: " + ", ".join(
        f"R={r}: 전체순위 {rr['global_reviews'][r]}건 / 하루 K={rr['daily_k_needed'][r]}" for r in rr["global_reviews"])]
    g = rep.get("groups") or {}
    if g:
        lines += ["", f"그룹 발견율(K={k}): {_f(g['group_discovery_rate'])} ({g['n_groups']}개 그룹) · "
                      f"처음 보는 그룹 {_f(g['first_seen_groups']['rate'])} ({g['first_seen_groups']['groups']}개) · "
                      f"그룹 없는 양성 재현율 {_f(g['ungrouped_positives']['recall'])} ({g['ungrouped_positives']['pos']}건)"]
    return "\n".join(lines)


def _f(v, nd: int = 4) -> str:
    return "-" if v is None else f"{v:.{nd}f}"
