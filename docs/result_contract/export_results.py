"""실제 실험 결과 → 연구 결과 묶음(INTERFACE §7-3) + 서비스 점수 파일(§1)을 쓴다. 초안.

지표 계산은 AI 저장소 whiteeye.bank_view.evaluate_bank 만 쓴다(새 평가 코드 없음). 쓰기 전에
스키마 · validate_results · 추가 대조(contract_check)를 모두 통과해야 하고, 이미 있는 run_id 폴더는 덮어쓰지 않는다.

  python export_results.py --candidates cand.parquet --config runs.json --out <폴더> [--ks 50,100,200,500,1000]
                           [--case-k 500] [--tx-ids 123,456] [--pattern-col pattern_id] [--allow-final]

cand.parquet : tx_id, day(9/1=0), is_laundering — bank_view.bank_candidates 결과. 라벨은 집계에만 쓰고 어떤 출력에도 넣지 않는다.
               패턴 열이 있으면 --pattern-col 로 준다. 070 은 0(→ 발견률 N/A)이 나와야 하고, 안 주면 null(세지 않음)이다.
runs.json    : [{"manifest": {run_id, bank_id, scenario, model_id, data_version, split_version, model_version, feature_set,
                              seeds, training_scope, evaluation_scope, status, created_at?, notes?},
                 "scores": "a.parquet" 또는 null(미실행),
                 "global_scores": "c.parquet"(C-ref 만, 전체 거래 tx_id · day · score → rank_global),
                 "score_source": {"data_version": ..., "score_as_of": "per_transaction_before_t"}(C-ref 필수)}]
  candidate_count 는 여기서 채운다.
출력 <out>/<run_id>/ : manifest.json · metrics.json · case_comparison.json · scores_<run_id>.parquet(미실행은 없음)

사례 행의 tx_id = 모든 모델의 날짜별 상위 case-k 합집합 + 지정 tx_id. 그래야 S2 에서 같은 거래를 모델 · 시나리오끼리 나란히 본다.
지정 tx_id 를 "맞힌 양성"처럼 라벨을 보고 골랐다면 그 사실을 notes 에 적는다(목록 자체가 라벨 힌트가 된다).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from contract_check import PARTS, SCOPE_OF, bv, check_bundle

EVAL_DAYS = (6, 7)
KS = (50, 100, 200, 500, 1000)
MODEL_RUN_ID = re.compile(r"[\w.-]+", re.ASCII)      # BE prepare_model_sample 이 받는 이름


def day_str(d: int) -> str:
    return (bv.DAY0 + timedelta(days=int(d))).isoformat()


def with_rank(df: pl.DataFrame, name: str) -> pl.DataFrame:
    """날짜 안 순위(1부터): 점수 내림차순, 동점 tx_id 오름차순 — 공통 평가기 · 점수 파일 계약과 같은 규칙."""
    return (df.sort(["day", "score", "tx_id"], descending=[False, True, False])
            .with_columns(pl.int_range(1, pl.len() + 1).over("day").cast(pl.Int64).alias(name)))


def _clean_scores(s: pl.DataFrame, what: str) -> pl.DataFrame:
    bad = {"is_laundering", "label", "y", "true_label", "pattern_id", "pattern_type", "group_id", "split"} & set(s.columns)
    if bad:
        raise ValueError(f"{what}: 금지 열 {sorted(bad)}")
    s = s.with_columns(pl.col("tx_id").cast(pl.Int64), pl.col("score").cast(pl.Float64))
    if not np.isfinite(s["score"].to_numpy()).all():     # check_scores 는 inf 를 거르지 않고, BE 는 거부한다
        raise ValueError(f"{what}: score 에 NaN · inf · 빈 값")
    return s


def score_run(ev: pl.DataFrame, cand: pl.DataFrame, run: dict) -> pl.DataFrame | None:
    """평가 후보 전체의 (tx_id, day, score, rank_in_bank[, rank_global]). 미실행이면 None."""
    m, s = run["manifest"], run.get("scores")
    if (m["status"] == "not_run") != (s is None):
        raise ValueError(f"{m['run_id']}: status 와 점수 유무가 안 맞음(미실행이면 scores 는 null)")
    if s is None:
        return None
    s = _clean_scores(s, m["run_id"])
    if m["scenario"] == "C-ref":
        chk = bv.check_cref(cand, s, run.get("score_source") or {}, m["data_version"], EVAL_DAYS)
        if not chk.usable:
            raise ValueError(f"{m['run_id']}: C-ref 재평가 조건 불일치 — {'; '.join(chk.reasons)}")
        s = s.filter(pl.col("tx_id").is_in(ev["tx_id"].implode()))      # 전체 시야 파일에서 후보만
    issues = bv.check_scores(ev["tx_id"], s)
    if issues:
        raise ValueError(f"{m['run_id']}: " + "; ".join(issues))
    r = with_rank(ev.select("tx_id", "day").join(s.select("tx_id", "score"), on="tx_id"), "rank_in_bank")
    g = run.get("global_scores")
    if g is not None:
        if m["scenario"] != "C-ref":
            raise ValueError(f"{m['run_id']}: rank_global 은 C-ref 에서만")
        g = with_rank(_clean_scores(g, "global_scores").select("tx_id", "day", "score"), "rank_global")
        r = r.join(g.select("tx_id", "rank_global"), on="tx_id", how="left")
        if r["rank_global"].null_count():
            raise ValueError(f"{m['run_id']}: global_scores 가 후보를 다 덮지 않음")
    return r


def case_rows(ev: pl.DataFrame, ranked: pl.DataFrame | None, manifest: dict, tx_ids: list[int], k: int) -> list[dict]:
    rows = ev.filter(pl.col("tx_id").is_in(tx_ids)).select("tx_id", "day").sort("day", "tx_id")
    if ranked is not None:
        rows = rows.join(ranked.drop("day"), on="tx_id", how="left", maintain_order="left")
    out = []
    for r in rows.iter_rows(named=True):
        c = {"bank_id": manifest["bank_id"], "tx_id": r["tx_id"], "day": day_str(r["day"]),
             "scenario": manifest["scenario"], "model_id": manifest["model_id"],
             "rank_in_bank": r.get("rank_in_bank"), "score": r.get("score"),
             "in_top_k": None if ranked is None else r["rank_in_bank"] <= k, "k": k,
             "as_of": f"{day_str(r['day'])}T23:59", "observation_scope": SCOPE_OF[manifest["scenario"]],
             "status": manifest["status"], "run_id": manifest["run_id"]}
        if manifest["scenario"] == "C-ref":
            c["rank_global"] = r.get("rank_global")
        out.append(c)
    return out


def export(cand: pl.DataFrame, runs: list[dict], out: Path | None, *, ks=KS, case_k: int = 500, tx_ids=(),
           allow_final: bool = False, pattern_col: str | None = None) -> dict[str, dict]:
    """runs 의 scores · global_scores 는 DataFrame. {run_id: {part: 내용}}을 돌려주고 out 이 있으면 파일로 쓴다."""
    cand = cand.with_columns(pl.col("tx_id").cast(pl.Int64))
    ev = cand.filter(pl.col("day").is_in(list(EVAL_DAYS))).sort("tx_id")
    if ev["tx_id"].is_duplicated().any():
        raise ValueError("후보에 tx_id 중복")
    if pattern_col and pattern_col not in ev.columns:      # evaluate_bank 는 없는 열을 조용히 null 로 둔다
        raise ValueError(f"후보에 패턴 열 없음: {pattern_col}")
    outside = set(tx_ids) - set(ev["tx_id"].to_list())
    if outside:
        raise ValueError(f"지정 tx_id 가 평가 후보 밖: {sorted(outside)[:5]}")
    ids = [r["manifest"]["run_id"] for r in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("run_id 중복 — 묶음 하나에 run 하나")
    ranked, pick = {}, set(tx_ids)
    for run in runs:
        m = run["manifest"]
        bv.check_bank_id(m["bank_id"])
        if not MODEL_RUN_ID.fullmatch(m["run_id"]):
            raise ValueError(f"run_id 에 파일 이름으로 못 쓰는 글자: {m['run_id']!r}")
        if m["status"] == "final" and not allow_final:
            raise ValueError("status=final 은 --allow-final 로만(임시 검증 결과를 확정으로 내지 않기)")
        ranked[m["run_id"]] = r = score_run(ev, cand, run)
        if r is not None:
            pick |= set(r.filter(pl.col("rank_in_bank") <= case_k)["tx_id"].to_list())
    n_day = {d: int((ev["day"] == d).sum()) for d in EVAL_DAYS}
    result = {}
    for run in runs:
        m = dict(run["manifest"], candidate_count=ev.height)
        m.setdefault("created_at", datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="seconds"))
        rid, r = m["run_id"], ranked[m["run_id"]]
        common = {"bank": m["bank_id"], "scenario": m["scenario"], "model_id": m["model_id"], "run_id": rid}
        if r is None:
            metrics = bv.not_run_rows(**common, ks=ks, eval_days=EVAL_DAYS, n_candidates={**n_day, "all": ev.height})
        else:
            metrics = bv.evaluate_bank(ev, r.select("tx_id", "score"), **common, status=m["status"], ks=ks,
                                       eval_days=EVAL_DAYS, pattern_col=pattern_col)
        cases = case_rows(ev, r, m, sorted(pick), case_k)
        issues = [f"[{layer}] {x}" for layer, xs in check_bundle(m, metrics, cases).items() for x in xs]
        if issues:
            raise ValueError(f"{rid}: 검사 실패\n  " + "\n  ".join(issues[:20]))
        scores = None if r is None else r.select(
            "tx_id", pl.col("day").map_elements(day_str, return_dtype=pl.String).alias("day"), "score",
            pl.col("rank_in_bank").alias("rank_in_day"), pl.lit(rid).alias("model_run_id")).sort("day", "rank_in_day")
        result[rid] = dict(zip(PARTS, (m, metrics, cases)), scores=scores)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for rid in result:
            if (out / rid).exists():
                raise FileExistsError(f"이미 있는 결과 폴더는 덮어쓰지 않음: {out / rid}")
        for rid, b in result.items():
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                d = Path(tmp) / rid
                d.mkdir()
                for part in PARTS:
                    write_json(d / f"{part}.json", b[part])
                if b["scores"] is not None:
                    b["scores"].write_parquet(d / f"scores_{rid}.parquet")
                d.rename(out / rid)
    return result


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n", "utf-8")


def _read(p):
    return None if p is None else pl.read_parquet(p)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ks", default=",".join(map(str, KS)))
    ap.add_argument("--case-k", type=int, default=500)
    ap.add_argument("--tx-ids", default="")
    ap.add_argument("--pattern-col")
    ap.add_argument("--allow-final", action="store_true")
    a = ap.parse_args()
    runs = json.loads(Path(a.config).read_text("utf-8"))
    for r in runs:
        r["scores"], r["global_scores"] = _read(r.get("scores")), _read(r.get("global_scores"))
    ints = lambda s: [int(x) for x in s.split(",") if x.strip()]  # noqa: E731
    res = export(pl.read_parquet(a.candidates), runs, Path(a.out), ks=ints(a.ks), case_k=a.case_k,
                 tx_ids=ints(a.tx_ids), allow_final=a.allow_final, pattern_col=a.pattern_col)
    for rid, b in res.items():
        print(f"{rid}: {b['manifest']['status']} · metrics {len(b['metrics'])}행 · 사례 {len(b['case_comparison'])}행 · "
              f"점수 {'없음' if b['scores'] is None else b['scores'].height}")


if __name__ == "__main__":
    main()
