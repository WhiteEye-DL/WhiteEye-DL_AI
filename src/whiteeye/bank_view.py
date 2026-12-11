"""은행 관측 범위(은행 시야) 평가 — 12/11 방향 확정(spec v0.6) 기준.

공통 명세: DATA_SPEC §9 · EXPERIMENT_SPEC §9 · INTERFACE_SPEC §7 (WhiteEye-DL.github.io spec/).

하는 일
  1. 원본 CSV 의 은행 문자열로 평가 후보를 만든다(`bank_candidates`). 은행 ID 를 정수로 바꾸지 않는다.
     정수로 바꾸면 012 와 0012 처럼 다른 은행이 합쳐진다(DATA §9-6).
  2. 후보의 날짜 · 구간별 양성 수를 기록값과 대조한다(`check_candidate_counts`).
  3. 점수 파일이 후보와 같은 tx_id 를 덮는지 확인한다(`check_scores`). A 점수 · C-ref 점수 공통.
  4. C-ref(기존 전체 시야 점수) 재평가 조건을 확인한다(`check_cref`). 데이터 버전 · tx_id · 시점이 다르면 참고만.
  5. B1 입력(공유 통계 1열)을 확인한다(`check_b1_features`).
  6. 같은 은행 · 날짜 · 후보 · K 로 지표를 계산해 연구 결과 metrics 행을 만든다(`evaluate_bank`).
  7. metrics · case_comparison · manifest 형식과 서로의 정합성을 확인한다(`validate_results`).

새 학습 · 데이터 재생성은 하지 않는다. 결과 수치는 실제 점수 파일이 있을 때만 만든다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from .evaluate import ap_auc, at_k, selected_mask

DAY0 = date(2022, 9, 1)
SPLIT_DAYS = {"history": [0], "train": [1, 2, 3, 4], "inner_val": [5], "eval": [6, 7]}  # common_v1 (9/1 = 0)
STATUSES = ("preliminary", "final", "not_run", "reference")
SCENARIOS = ("A", "B1", "C-ref")
SCOPES = ("bank_involved", "bank_plus_shared_stats", "all_banks")
_BANK_RE = re.compile(r"^[0-9]+$")
_FORBIDDEN = {"is_laundering", "label", "y", "pattern_id", "pattern_type", "group_id", "group_size", "split"}

# 원본 CSV 기준 기록값(12/11 재계산, spec DATA §9-2). 전처리 뒤 건수는 따로 대조한다.
RECORDED_POSITIVES = {
    "070": {"train": 228, "inner_val": 61, "eval": 133, "eval_daily": {6: 68, 7: 65}},
    "012": {"train": 48, "inner_val": 20, "eval": 28, "eval_daily": {6: 13, 7: 15}},
}


def check_bank_id(bank) -> str:
    """은행 ID 는 원본 문자열(숫자만, 앞자리 0 유지). 정수 · 빈 값은 거부."""
    if not isinstance(bank, str) or not _BANK_RE.match(bank):
        raise ValueError(f"은행 ID 는 원본 문자열이어야 함(예 '070'): {bank!r}")
    return bank


# ---------------------------------------------------------------------------- 원본 · 후보
def read_raw_bank_columns(csv_path) -> pl.DataFrame:
    """원본 HI-Small_Trans.csv 에서 평가 후보에 필요한 열만 문자열 그대로 읽는다.

    tx_id = 헤더를 뺀 데이터 행 순번(0부터, DATA §3), day = 9/1 을 0 으로 한 날짜 번호.
    """
    df = pl.read_csv(csv_path, columns=[0, 1, 3, 10], infer_schema_length=0)
    df.columns = ["timestamp", "from_bank", "to_bank", "is_laundering"]
    return raw_frame(df)


def raw_frame(df: pl.DataFrame) -> pl.DataFrame:
    """timestamp('YYYY/MM/DD HH:MM') · from_bank · to_bank(문자열) · is_laundering 을 받아 tx_id · day 를 붙인다."""
    for c in ("from_bank", "to_bank"):
        if df.schema[c] != pl.String:
            raise ValueError(f"{c} 는 원본 문자열이어야 함(정수로 읽으면 앞자리 0 이 사라짐): {df.schema[c]}")
    if "tx_id" not in df.columns:
        df = df.with_row_index("tx_id")
    d = pl.col("timestamp").str.slice(0, 10).str.strptime(pl.Date, "%Y/%m/%d")
    return df.with_columns(pl.col("tx_id").cast(pl.Int64), (d - pl.lit(DAY0)).dt.total_days().cast(pl.Int32).alias("day"),
                           pl.col("is_laundering").cast(pl.Int8))


def bank_candidates(raw: pl.DataFrame, bank: str, days=None) -> pl.DataFrame:
    """그 은행이 보내거나 받은 거래(관측 범위 A). direction: 0 내부, 1 당행→타행, 2 타행→당행."""
    bank = check_bank_id(bank)
    out = raw.filter((pl.col("from_bank") == bank) | (pl.col("to_bank") == bank))
    if days is not None:
        out = out.filter(pl.col("day").is_in(list(days)))
    return out.with_columns(
        pl.when((pl.col("from_bank") == bank) & (pl.col("to_bank") == bank)).then(0)
        .when(pl.col("from_bank") == bank).then(1).otherwise(2).cast(pl.Int8).alias("direction")
    ).sort("tx_id")


def candidate_counts(cand: pl.DataFrame) -> dict:
    """구간별 · 평가 날짜별 거래 수와 양성 수."""
    out = {}
    for name, ds in SPLIT_DAYS.items():
        m = cand.filter(pl.col("day").is_in(ds))
        out[name] = {"n": m.height, "pos": int(m["is_laundering"].sum() or 0)}
    ev = cand.filter(pl.col("day").is_in(SPLIT_DAYS["eval"]))
    out["eval_daily"] = {int(d): {"n": int(n), "pos": int(p)} for d, n, p in
                         ev.group_by("day").agg(pl.len(), pl.col("is_laundering").sum()).sort("day").rows()}
    return out


def check_candidate_counts(cand: pl.DataFrame, expected: dict) -> list[str]:
    """기록값(train · inner_val · eval 양성 수, eval_daily)과 다르면 문제 목록을 돌려준다."""
    got = candidate_counts(cand)
    issues = []
    for k in ("train", "inner_val", "eval"):
        if k in expected and got[k]["pos"] != expected[k]:
            issues.append(f"{k} 양성 {got[k]['pos']} ≠ 기록 {expected[k]}")
    for d, p in expected.get("eval_daily", {}).items():
        g = got["eval_daily"].get(int(d), {"pos": 0})["pos"]
        if g != p:
            issues.append(f"평가 day {d} 양성 {g} ≠ 기록 {p}")
    return issues


def integer_merge_effect(raw: pl.DataFrame, bank: str) -> dict:
    """정수 ID 로 걸렀을 때 섞여 들어오는 다른 원본 은행 문자열과 그 거래 수 · 양성 수(DATA §9-6)."""
    bank = check_bank_id(bank)
    n = int(bank)
    as_int = raw.filter((pl.col("from_bank").cast(pl.Int64) == n) | (pl.col("to_bank").cast(pl.Int64) == n))
    extra = as_int.filter((pl.col("from_bank") != bank) & (pl.col("to_bank") != bank))
    others = sorted({b for b in extra["from_bank"].to_list() + extra["to_bank"].to_list() if int(b) == n})
    return {"extra_rows": extra.height, "extra_pos": int(extra["is_laundering"].sum() or 0), "merged_strings": others}


# ---------------------------------------------------------------------------- 점수 · C-ref · B1 확인
def check_scores(cand_tx: pl.Series | list, scores: pl.DataFrame) -> list[str]:
    """점수 파일(tx_id, score)이 후보를 정확히 한 번씩 덮는지. 금지 열(라벨 · 패턴)도 확인."""
    issues = []
    bad = _FORBIDDEN & set(scores.columns)
    if bad:
        issues.append(f"점수 파일에 금지 열: {sorted(bad)}")
    if not {"tx_id", "score"} <= set(scores.columns):
        return issues + ["tx_id · score 열 필요"]
    if scores["tx_id"].is_duplicated().any():
        issues.append(f"tx_id 중복 {int(scores['tx_id'].is_duplicated().sum())}행")
    if scores["score"].is_null().any() or scores["score"].cast(pl.Float64).is_nan().any():
        issues.append("score 에 빈 값 · NaN")
    want, have = set(pl.Series(cand_tx).to_list()), set(scores["tx_id"].to_list())
    if want - have:
        issues.append(f"후보 중 점수 없음 {len(want - have)}건")
    if have - want:
        issues.append(f"후보 밖 tx_id {len(have - want)}건")
    return issues


@dataclass
class CrefCheck:
    usable: bool
    status: str          # reference(같은 후보 재평가 가능) 또는 not_run
    reasons: list


def check_cref(cand: pl.DataFrame, scores: pl.DataFrame, score_manifest: dict, data_version: str,
               eval_days=(6, 7)) -> CrefCheck:
    """기존 전체 시야 점수를 070 후보로 다시 잴 수 있는지(D-V3). 하나라도 안 맞으면 참고 자료로만 둔다.

    조건: 데이터 버전 같음 · 점수가 평가 날짜 후보 tx_id 를 모두 덮음 · 점수 시점(as_of)이 평가 날짜를 넘지 않음.
    통과해도 결과 status 는 'reference'(C-ref 는 A 점수가 아님).
    """
    reasons = []
    if score_manifest.get("data_version") != data_version:
        reasons.append(f"데이터 버전 다름: {score_manifest.get('data_version')} ≠ {data_version}")
    ev = cand.filter(pl.col("day").is_in(list(eval_days)))
    reasons += [f"tx_id: {m}" for m in check_scores(ev["tx_id"], scores.filter(pl.col("tx_id").is_in(ev["tx_id"].implode())))]
    as_of = score_manifest.get("score_as_of")
    if as_of not in ("per_transaction_before_t", "day_close"):
        reasons.append(f"점수 시점 불명 또는 다름: {as_of!r}")
    return CrefCheck(usable=not reasons, status="reference" if not reasons else "not_run", reasons=reasons)


def check_b1_features(b1: pl.DataFrame, a_tx: pl.Series | list, col: str = "b1_recv_unique_senders_24h") -> list[str]:
    """B1 입력: tx_id + 공유 통계 1열. A 후보와 같은 tx_id, 중복 없음, 0 이상 정수, 라벨 · 패턴 열 없음."""
    issues = []
    extra = set(b1.columns) - {"tx_id", col}
    if extra:
        issues.append(f"B1 파일에 다른 열: {sorted(extra)} (공유 통계는 1개만)")
    if col not in b1.columns:
        return issues + [f"{col} 열 없음"]
    if b1["tx_id"].is_duplicated().any():
        issues.append("tx_id 중복")
    v = b1[col]
    if v.is_null().any():
        issues.append("빈 값")
    elif not v.dtype.is_integer() or (v < 0).any():
        issues.append("B1 값은 0 이상 정수여야 함")
    want, have = set(pl.Series(a_tx).to_list()), set(b1["tx_id"].to_list())
    if want != have:
        issues.append(f"A 후보와 tx_id 다름(빠짐 {len(want - have)} · 추가 {len(have - want)})")
    return issues


# ---------------------------------------------------------------------------- 평가
def evaluate_bank(cand: pl.DataFrame, scores: pl.DataFrame, *, bank: str, scenario: str, model_id: str,
                  run_id: str, status: str = "preliminary", ks=(500,), eval_days=(6, 7),
                  pattern_col: str | None = None) -> list[dict]:
    """같은 은행 · 날짜 · 후보 · K 로 metrics 행(INTERFACE §7-3)을 만든다. 날짜별 행 + 구간 합계('all') 행.

    - 하루 조사량은 min(K, 그날 후보 수)(D-V5). k_ratio = K ÷ 그날 후보 수(합계 행은 조사 건수 ÷ 후보 수).
    - 패턴 수는 pattern_col 이 있을 때만 센다. 그 은행 후보 양성에 패턴이 없으면 0 → 발견률 N/A.
    - 점수 파일이 후보를 정확히 덮지 않으면 ValueError(다른 후보로 잰 수치를 만들지 않음).
    """
    check_bank_id(bank)
    if scenario not in SCENARIOS or status not in STATUSES:
        raise ValueError(f"scenario/status 값 확인: {scenario}, {status}")
    ev = cand.filter(pl.col("day").is_in(list(eval_days))).sort("tx_id")
    issues = check_scores(ev["tx_id"], scores)
    if issues:
        raise ValueError("점수 파일이 평가 후보와 맞지 않음: " + "; ".join(issues))
    ev = ev.join(scores.select("tx_id", pl.col("score").cast(pl.Float64)), on="tx_id", how="left")
    y, s, tie, day = (ev["is_laundering"].to_numpy(), ev["score"].to_numpy(), ev["tx_id"].to_numpy(), ev["day"].to_numpy())
    rows = []
    for k in ks:
        sel = selected_mask(s, tie, day, int(k), "daily")
        for d in [*sorted(set(int(x) for x in day)), "all"]:
            m = np.ones(len(y), bool) if d == "all" else day == d
            r = at_k(y[m], sel[m])
            n_cand = int(m.sum())
            npat = ndet = None
            if pattern_col and pattern_col in ev.columns:
                pm = ev.filter(pl.Series(m) & (pl.col("is_laundering") == 1) & pl.col(pattern_col).is_not_null())
                npat = pm[pattern_col].n_unique()
                det = ev.filter(pl.Series(m & sel) & (pl.col("is_laundering") == 1) & pl.col(pattern_col).is_not_null())
                ndet = det[pattern_col].n_unique()
            rows.append({
                "bank_id": bank, "scenario": scenario, "model_id": model_id,
                "day": "all" if d == "all" else (DAY0.fromordinal(DAY0.toordinal() + d)).isoformat(),
                "k": int(k), "k_ratio": (r["reviewed"] / n_cand if d == "all" else int(k) / n_cand) if n_cand else None,
                "n_candidates": n_cand, "n_positives": int(y[m].sum()), "n_reviewed": r["reviewed"],
                "n_tp": r["hits"], "n_fp": r["reviewed"] - r["hits"],
                "ap": ap_auc(y[m], s[m])["average_precision"],
                "recall_at_k": r["recall"], "precision_at_k": r["precision"],
                "n_observable_patterns": npat, "n_detected_patterns": ndet,
                "status": status, "run_id": run_id,
            })
    return rows


def not_run_rows(*, bank: str, scenario: str, model_id: str, run_id: str, ks=(500,), eval_days=(6, 7),
                 n_candidates: dict | None = None) -> list[dict]:
    """미실행 조합 행. 지표는 모두 None(화면은 N/A). 가짜 수치를 넣지 않는다."""
    check_bank_id(bank)
    rows = []
    for k in ks:
        for d in [*eval_days, "all"]:
            n = (n_candidates or {}).get(d, 0)
            rows.append({"bank_id": bank, "scenario": scenario, "model_id": model_id,
                         "day": "all" if d == "all" else (DAY0.fromordinal(DAY0.toordinal() + d)).isoformat(),
                         "k": int(k), "k_ratio": None, "n_candidates": int(n), "n_positives": None,
                         "n_reviewed": None, "n_tp": None, "n_fp": None, "ap": None, "recall_at_k": None,
                         "precision_at_k": None, "n_observable_patterns": None, "n_detected_patterns": None,
                         "status": "not_run", "run_id": run_id})
    return rows


# ---------------------------------------------------------------------------- 결과 파일 형식 확인
METRIC_KEYS = ("bank_id", "scenario", "model_id", "day", "k", "k_ratio", "n_candidates", "n_positives", "n_reviewed",
               "n_tp", "n_fp", "ap", "recall_at_k", "precision_at_k", "n_observable_patterns",
               "n_detected_patterns", "status", "run_id")
CASE_KEYS = ("bank_id", "tx_id", "day", "scenario", "model_id", "rank_in_bank", "score", "in_top_k", "k", "as_of",
             "observation_scope", "status", "run_id")
CASE_OPTIONAL = ("rank_global",)
MANIFEST_KEYS = ("run_id", "bank_id", "scenario", "model_id", "data_version", "split_version", "model_version",
                 "feature_set", "seeds", "training_scope", "evaluation_scope", "candidate_count", "status", "created_at")
MANIFEST_OPTIONAL = ("notes",)
_METRIC_VALUES = ("ap", "recall_at_k", "precision_at_k", "n_positives", "n_reviewed", "n_tp", "n_fp", "k_ratio")


def _keys(row: dict, req, opt, where) -> list[str]:
    out = []
    miss, extra = set(req) - set(row), set(row) - set(req) - set(opt)
    if miss:
        out.append(f"{where}: 빠진 칸 {sorted(miss)}")
    if extra:
        out.append(f"{where}: 정의에 없는 칸 {sorted(extra)}")
    return out


def validate_results(manifest: dict, metrics: list[dict], cases: list[dict] | None = None) -> list[str]:
    """연구 결과 묶음(INTERFACE §7-3 · spec schemas/research_*.schema.json)의 형식과 서로의 정합성.

    - 칸 이름 · 은행 ID 문자열 · scenario · status 값
    - 모든 행의 run_id · bank_id · scenario 가 manifest 와 같음
    - not_run 행은 지표가 모두 None, 다른 상태는 AP · 재현율 · 정밀도가 0~1
    - n_tp + n_fp = n_reviewed, n_reviewed ≤ min(K, 후보 수)(날짜 행)
    - 사례 비교: rank_global 은 C-ref 에서만, 같은 (tx_id, 시나리오, 모델) 중복 없음
    """
    issues = _keys(manifest, MANIFEST_KEYS, MANIFEST_OPTIONAL, "manifest")
    for f in ("bank_id",):
        if not (isinstance(manifest.get(f), str) and _BANK_RE.match(manifest[f])):
            issues.append("manifest: bank_id 는 원본 문자열")
    if manifest.get("scenario") not in SCENARIOS:
        issues.append(f"manifest: scenario 값 {manifest.get('scenario')!r}")
    if manifest.get("status") not in STATUSES:
        issues.append(f"manifest: status 값 {manifest.get('status')!r}")
    if manifest.get("scenario") == "C-ref" and manifest.get("status") in ("preliminary", "final"):
        issues.append("manifest: C-ref 는 A 점수가 아님 — status 는 reference 또는 not_run")
    ident = {k: manifest.get(k) for k in ("run_id", "bank_id", "scenario")}
    for i, r in enumerate(metrics):
        w = f"metrics[{i}]"
        issues += _keys(r, METRIC_KEYS, (), w)
        for k, v in ident.items():
            if r.get(k) != v:
                issues.append(f"{w}: {k} {r.get(k)!r} ≠ manifest {v!r}")
        if not (isinstance(r.get("bank_id"), str) and _BANK_RE.match(r["bank_id"])):
            issues.append(f"{w}: bank_id 는 원본 문자열")
        if r.get("status") not in STATUSES:
            issues.append(f"{w}: status 값 {r.get('status')!r}")
        if r.get("status") == "not_run":
            filled = [k for k in _METRIC_VALUES if r.get(k) is not None]
            if filled:
                issues.append(f"{w}: 미실행인데 값이 있음 {filled}")
            continue
        for k in ("ap", "recall_at_k", "precision_at_k"):
            v = r.get(k)
            if v is not None and not (0 <= v <= 1):
                issues.append(f"{w}: {k} 범위 밖 {v}")
        tp, fp, rev = r.get("n_tp"), r.get("n_fp"), r.get("n_reviewed")
        if None not in (tp, fp, rev) and tp + fp != rev:
            issues.append(f"{w}: n_tp + n_fp ≠ n_reviewed")
        if r.get("day") != "all" and rev is not None and rev > min(r.get("k", 0), r.get("n_candidates", 0)):
            issues.append(f"{w}: 조사 건수가 min(K, 후보 수)보다 큼")
        npat, ndet = r.get("n_observable_patterns"), r.get("n_detected_patterns")
        if npat is not None and ndet is not None and ndet > npat:
            issues.append(f"{w}: 발견 패턴 수 > 관측 패턴 수")
    seen = set()
    for i, c in enumerate(cases or []):
        w = f"case_comparison[{i}]"
        issues += _keys(c, CASE_KEYS, CASE_OPTIONAL, w)
        if _FORBIDDEN & set(c):
            issues.append(f"{w}: 금지 열 {sorted(_FORBIDDEN & set(c))}")
        if c.get("run_id") != ident["run_id"] or c.get("bank_id") != ident["bank_id"]:
            issues.append(f"{w}: run_id · bank_id 가 manifest 와 다름")
        if c.get("observation_scope") not in SCOPES:
            issues.append(f"{w}: observation_scope 값 {c.get('observation_scope')!r}")
        if c.get("rank_global") is not None and c.get("scenario") != "C-ref":
            issues.append(f"{w}: rank_global 은 C-ref 에서만")
        if c.get("status") == "not_run" and any(c.get(k) is not None for k in ("rank_in_bank", "score", "in_top_k")):
            issues.append(f"{w}: 미실행인데 순위 · 점수가 있음")
        key = (c.get("tx_id"), c.get("scenario"), c.get("model_id"))
        if key in seen:
            issues.append(f"{w}: 같은 (tx_id, scenario, model_id) 중복")
        seen.add(key)
    return issues
