"""export_results — 손으로 셀 수 있는 작은 합성 후보."""
import json
import os
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from contract_check import bundles, check_bundle, read_bundle
from export_results import export

HERE = Path(__file__).resolve().parents[1]
# day 5 한 건은 평가 밖. 9/7: 10~13(양성 11), 9/8: 20~22(양성 20)
CAND = pl.DataFrame({"tx_id": [1, 10, 11, 12, 13, 20, 21, 22], "day": [5, 6, 6, 6, 6, 7, 7, 7],
                     "is_laundering": [1, 0, 1, 0, 0, 1, 0, 0]})
# 9/7 순위 11 · 10 · 12 · 13 (10 과 12 동점 → tx_id 순), 9/8 순위 21 · 20 · 22
A = pl.DataFrame({"tx_id": [10, 11, 12, 13, 20, 21, 22], "score": [0.5, 0.9, 0.5, 0.1, 0.4, 0.8, 0.2]})


def man(run_id="a1", scenario="A", status="preliminary", **kw):
    return {"run_id": run_id, "bank_id": "070", "scenario": scenario, "model_id": "M-" + run_id,
            "data_version": "wk1212-test", "split_version": "common_v1", "model_version": "s42", "feature_set": "f",
            "seeds": [42], "training_scope": "t", "evaluation_scope": "e", "status": status,
            "created_at": "2026-12-12T12:00:00+09:00", **kw}


def cref_run(**kw):
    glob = pl.concat([CAND.filter(pl.col("day") >= 6).select("tx_id", "day").join(A, on="tx_id"),
                      pl.DataFrame({"tx_id": [90, 91, 92], "day": [6, 6, 7], "score": [1.0, 0.6, 0.05]})])
    return {"manifest": man("c1", "C-ref", "reference"), "scores": glob.select("tx_id", "score"), "global_scores": glob,
            "score_source": {"data_version": "wk1212-test", "score_as_of": "per_transaction_before_t"}, **kw}


def test_hand_computed_metrics_ranks_and_score_file():
    b = export(CAND, [{"manifest": man(), "scores": A}], None, ks=(1, 2), case_k=1, tx_ids=[13])["a1"]
    by = {(r["k"], r["day"]): r for r in b["metrics"]}
    assert (by[1, "2022-09-07"]["n_tp"], by[1, "2022-09-08"]["n_tp"], by[1, "all"]["recall_at_k"]) == (1, 0, 0.5)
    assert (by[2, "all"]["n_tp"], by[2, "all"]["precision_at_k"], by[2, "2022-09-07"]["k_ratio"]) == (2, 0.5, 0.5)
    assert b["manifest"]["candidate_count"] == 7
    assert [(c["tx_id"], c["rank_in_bank"], c["in_top_k"]) for c in b["case_comparison"]] == \
        [(11, 1, True), (13, 4, False), (21, 1, True)]
    s = b["scores"]
    assert s.columns == ["tx_id", "day", "score", "rank_in_day", "model_run_id"]
    assert s.filter(pl.col("day") == "2022-09-07")["tx_id"].to_list() == [11, 10, 12, 13]
    assert s["rank_in_day"].to_list() == [1, 2, 3, 4, 1, 2, 3]


def test_cases_are_the_same_transactions_across_runs_and_not_run_is_empty():
    b2 = A.with_columns(-pl.col("score"))           # 거꾸로 매긴 모델: 1위 13 · 22
    res = export(CAND, [{"manifest": man(), "scores": A}, {"manifest": man("a2"), "scores": b2}, cref_run(),
                        {"manifest": man("b1", "B1", "not_run", seeds=[]), "scores": None}], None, ks=(1,), case_k=1)
    ids = {rid: [c["tx_id"] for c in b["case_comparison"]] for rid, b in res.items()}
    assert set(map(tuple, ids.values())) == {(11, 13, 21, 22)}
    assert all(c["score"] is None and c["in_top_k"] is None for c in res["b1"]["case_comparison"])
    assert res["b1"]["scores"] is None and all(r["ap"] is None for r in res["b1"]["metrics"])
    assert res["b1"]["metrics"][0]["n_candidates"] == 4


def test_cref_keeps_global_and_bank_rank_apart():
    c = {r["tx_id"]: r for r in export(CAND, [cref_run()], None, ks=(1,), case_k=1)["c1"]["case_comparison"]}
    assert (c[11]["rank_in_bank"], c[11]["rank_global"], c[11]["observation_scope"]) == (1, 2, "all_banks")


@pytest.mark.parametrize("run,msg", [
    ({"manifest": man(), "scores": A.head(6)}, "점수 없음"),
    ({"manifest": man(), "scores": pl.concat([A, pl.DataFrame({"tx_id": [99], "score": [0.1]})])}, "후보 밖"),
    ({"manifest": man(), "scores": A.with_columns(pl.lit(1).alias("is_laundering"))}, "금지 열"),
    ({"manifest": man(), "scores": A.with_columns(pl.lit(float("inf")).alias("score"))}, "inf"),
    ({"manifest": man(bank_id="70 "), "scores": A}, "원본 문자열"),
    ({"manifest": man(status="not_run"), "scores": A}, "미실행"),
    ({"manifest": man(), "scores": None}, "미실행"),
    ({"manifest": man(status="final"), "scores": A}, "allow-final"),
    ({"manifest": man(run_id="a/1"), "scores": A}, "파일 이름"),
    (cref_run(score_source={"data_version": "other", "score_as_of": None}), "데이터 버전"),
    ({"manifest": man(), "scores": A, "global_scores": A}, "C-ref"),
    ({"manifest": man("c1", "C-ref", "preliminary"), "scores": A, "score_source": cref_run()["score_source"]}, "A 점수가 아님"),
])
def test_refuses(run, msg):
    with pytest.raises(ValueError, match=msg):
        export(CAND, [run], None, ks=(1,), case_k=1)


def test_pattern_column_is_explicit():
    run = [{"manifest": man(), "scores": A}]
    none = CAND.with_columns(pl.lit(None, pl.Int64).alias("pattern_id"))
    n = lambda cand, **kw: export(cand, run, None, ks=(1,), case_k=1, **kw)["a1"]["metrics"][0]["n_observable_patterns"]  # noqa: E731
    assert n(CAND) is None and n(none, pattern_col="pattern_id") == 0
    with pytest.raises(ValueError, match="패턴 열 없음"):
        n(CAND, pattern_col="pattern_id")


def test_case_outside_candidates_refused():
    with pytest.raises(ValueError, match="평가 후보 밖"):
        export(CAND, [{"manifest": man(), "scores": A}], None, tx_ids=[1])


def test_cli_writes_once_and_files_pass(tmp_path):
    CAND.write_parquet(tmp_path / "cand.parquet")
    A.write_parquet(tmp_path / "a.parquet")
    (tmp_path / "runs.json").write_text(json.dumps([{"manifest": man(), "scores": str(tmp_path / "a.parquet")}]), "utf-8")
    cmd = [sys.executable, "-B", str(HERE / "export_results.py"), "--candidates", str(tmp_path / "cand.parquet"), "--config",
           str(tmp_path / "runs.json"), "--out", str(tmp_path / "out"), "--ks", "1,2", "--case-k", "2"]
    first = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           env={**os.environ, "PYTHONUTF8": "1"})
    assert first.returncode == 0, first.stderr
    [p] = bundles(tmp_path / "out")
    assert not any(check_bundle(*read_bundle(p)).values())
    assert (p.parent / "scores_a1.parquet").exists() and "is_laundering" not in p.with_name("case_comparison.json").read_text("utf-8")
    again = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           env={**os.environ, "PYTHONUTF8": "1"})
    assert again.returncode != 0 and "덮어쓰지 않음" in again.stderr
