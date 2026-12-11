"""은행 시야 평가 — 손으로 계산할 수 있는 작은 합성 예제 (spec v0.6 DATA §9 · EXPERIMENT §9 · INTERFACE §7)."""
import numpy as np
import polars as pl
import pytest

import whiteeye.bank_view as bv


def raw(rows):
    """rows: (timestamp, from_bank, to_bank, y)."""
    return bv.raw_frame(pl.DataFrame(rows, schema={"timestamp": pl.String, "from_bank": pl.String,
                                                   "to_bank": pl.String, "is_laundering": pl.String}, orient="row"))


RAW = raw([
    ("2022/09/02 00:01", "070", "011", "1"),   # 0 train, 070 송금, 양성
    ("2022/09/02 00:02", "011", "070", "0"),   # 1 train, 070 수취
    ("2022/09/02 00:03", "0070", "011", "1"),  # 2 다른 은행(0070) — 정수로는 70
    ("2022/09/06 10:00", "070", "070", "0"),   # 3 inner_val, 내부
    ("2022/09/07 09:00", "070", "012", "1"),   # 4 eval 9/7
    ("2022/09/07 09:05", "070", "012", "0"),   # 5 eval 9/7
    ("2022/09/07 09:06", "070", "013", "0"),   # 6 eval 9/7
    ("2022/09/08 11:00", "014", "070", "1"),   # 7 eval 9/8
    ("2022/09/08 11:01", "070", "015", "0"),   # 8 eval 9/8
    ("2022/09/08 12:00", "016", "017", "1"),   # 9 070 관여 없음
])


def test_bank_id_must_be_original_string():
    for bad in (70, "70a", "", None):
        with pytest.raises(ValueError):
            bv.check_bank_id(bad)
    assert bv.check_bank_id("070") == "070"


def test_raw_frame_rejects_integer_bank_columns():
    df = pl.DataFrame({"timestamp": ["2022/09/02 00:01"], "from_bank": [70], "to_bank": [11], "is_laundering": ["0"]})
    with pytest.raises(ValueError):
        bv.raw_frame(df)


def test_candidates_use_original_string_and_direction():
    c = bv.bank_candidates(RAW, "070")
    assert c["tx_id"].to_list() == [0, 1, 3, 4, 5, 6, 7, 8]          # 0070(tx 2) · 무관(tx 9) 제외
    assert dict(zip(c["tx_id"], c["direction"])) == {0: 1, 1: 2, 3: 0, 4: 1, 5: 1, 6: 1, 7: 2, 8: 1}
    assert c.filter(pl.col("tx_id") == 0)["day"].item() == 1          # 9/2 = day 1


def test_integer_merge_effect_reports_other_strings():
    e = bv.integer_merge_effect(RAW, "070")
    assert e == {"extra_rows": 1, "extra_pos": 1, "merged_strings": ["0070"]}


def test_candidate_counts_and_check():
    c = bv.bank_candidates(RAW, "070")
    got = bv.candidate_counts(c)
    assert got["train"] == {"n": 2, "pos": 1} and got["inner_val"] == {"n": 1, "pos": 0}
    assert got["eval"] == {"n": 5, "pos": 2} and got["eval_daily"] == {6: {"n": 3, "pos": 1}, 7: {"n": 2, "pos": 1}}
    assert bv.check_candidate_counts(c, {"train": 1, "inner_val": 0, "eval": 2, "eval_daily": {6: 1, 7: 1}}) == []
    issues = bv.check_candidate_counts(c, {"train": 2, "eval_daily": {6: 0}})
    assert len(issues) == 2


def scores_for(tx, s):
    return pl.DataFrame({"tx_id": tx, "score": s})


def test_check_scores_catches_mismatch():
    assert bv.check_scores([1, 2], scores_for([1, 2], [0.1, 0.2])) == []
    assert any("점수 없음" in m for m in bv.check_scores([1, 2, 3], scores_for([1, 2], [0.1, 0.2])))
    assert any("후보 밖" in m for m in bv.check_scores([1], scores_for([1, 2], [0.1, 0.2])))
    assert any("중복" in m for m in bv.check_scores([1], scores_for([1, 1], [0.1, 0.2])))
    assert any("NaN" in m for m in bv.check_scores([1], scores_for([1], [float("nan")])))
    leak = scores_for([1], [0.1]).with_columns(pl.lit(1).alias("is_laundering"))
    assert any("금지 열" in m for m in bv.check_scores([1], leak))


def eval_scores():
    # 9/7: tx4(양) 0.9 · tx5 0.8 · tx6 0.1 / 9/8: tx7(양) 0.2 · tx8 0.7
    return scores_for([4, 5, 6, 7, 8], [0.9, 0.8, 0.1, 0.2, 0.7])


def test_evaluate_bank_hand_computed():
    c = bv.bank_candidates(RAW, "070")
    rows = bv.evaluate_bank(c, eval_scores(), bank="070", scenario="A", model_id="E1-LightGBM",
                            run_id="r1", ks=(1, 500))
    by = {(r["k"], r["day"]): r for r in rows}
    d7, d8, a = by[(1, "2022-09-07")], by[(1, "2022-09-08")], by[(1, "all")]
    assert (d7["n_candidates"], d7["n_tp"], d7["n_fp"], d7["k_ratio"]) == (3, 1, 0, 1 / 3)
    assert (d8["n_tp"], d8["recall_at_k"]) == (0, 0.0)
    assert (a["n_reviewed"], a["n_tp"], a["recall_at_k"], a["precision_at_k"], a["k_ratio"]) == (2, 1, 0.5, 0.5, 2 / 5)
    # K 가 후보 수보다 크면 그날 전부(min(K, N_day))
    assert by[(500, "2022-09-07")]["n_reviewed"] == 3 and by[(500, "all")]["n_tp"] == 2
    assert all(r["n_observable_patterns"] is None for r in rows)       # 패턴 열 없음 → N/A
    assert bv.validate_results(manifest("r1", "A", "preliminary"), rows) == []


def test_evaluate_bank_refuses_other_candidates():
    c = bv.bank_candidates(RAW, "070")
    with pytest.raises(ValueError):
        bv.evaluate_bank(c, scores_for([4, 5, 6, 7], [0.9, 0.8, 0.1, 0.2]), bank="070", scenario="A",
                         model_id="m", run_id="r")
    with pytest.raises(ValueError):
        bv.evaluate_bank(c, eval_scores(), bank=70, scenario="A", model_id="m", run_id="r")


def test_pattern_counts_only_when_column_present():
    c = bv.bank_candidates(RAW, "070").with_columns(
        pl.when(pl.col("tx_id") == 4).then(pl.lit("P1")).otherwise(None).alias("pattern_id"))
    rows = bv.evaluate_bank(c, eval_scores(), bank="070", scenario="A", model_id="m", run_id="r", ks=(1,),
                            pattern_col="pattern_id")
    a = [r for r in rows if r["day"] == "all"][0]
    assert (a["n_observable_patterns"], a["n_detected_patterns"]) == (1, 1)


def manifest(run_id, scenario, status):
    return {"run_id": run_id, "bank_id": "070", "scenario": scenario, "model_id": "E1-LightGBM",
            "data_version": "HI-Small-892825fe-bdbf752d", "split_version": "common_v1", "model_version": "s42",
            "feature_set": "a070", "seeds": [42], "training_scope": "070 A 9/2~5", "evaluation_scope": "070 관여 9/7~8",
            "candidate_count": 5, "status": status, "created_at": "2026-12-11T23:00:00+09:00"}


def test_not_run_rows_are_valid_and_empty():
    rows = bv.not_run_rows(bank="070", scenario="A", model_id="E1-LightGBM", run_id="r0", n_candidates={6: 3, 7: 2})
    assert all(r["ap"] is None and r["status"] == "not_run" for r in rows)
    assert bv.validate_results(manifest("r0", "A", "not_run"), rows) == []


def test_validate_results_catches_errors():
    c = bv.bank_candidates(RAW, "070")
    rows = bv.evaluate_bank(c, eval_scores(), bank="070", scenario="A", model_id="m", run_id="r1", ks=(1,))
    m = manifest("r1", "A", "preliminary")
    bad = [dict(rows[0], bank_id=70), dict(rows[1], run_id="other"), dict(rows[2], n_fp=99)]
    issues = bv.validate_results(m, bad)
    assert any("bank_id" in s for s in issues) and any("run_id" in s for s in issues) and any("n_tp + n_fp" in s for s in issues)
    fake = dict(bv.not_run_rows(bank="070", scenario="A", model_id="m", run_id="r1")[0], ap=0.5)
    assert any("미실행인데" in s for s in bv.validate_results(m, [fake]))
    assert any("C-ref 는 A 점수가 아님" in s for s in bv.validate_results(manifest("r1", "C-ref", "final"), []))
    assert any("정의에 없는 칸" in s for s in bv.validate_results(dict(m, extra=1), []))


def case(**kw):
    base = {"bank_id": "070", "tx_id": 4, "day": "2022-09-07", "scenario": "A", "model_id": "m", "rank_in_bank": 1,
            "score": 0.9, "in_top_k": True, "k": 500, "as_of": "2022-09-07T23:59",
            "observation_scope": "bank_involved", "status": "preliminary", "run_id": "r1"}
    base.update(kw)
    return base


def test_case_comparison_rules():
    m = manifest("r1", "A", "preliminary")
    assert bv.validate_results(m, [], [case()]) == []
    assert any("rank_global" in s for s in bv.validate_results(m, [], [case(rank_global=1029)]))
    assert any("금지 열" in s for s in bv.validate_results(m, [], [case(is_laundering=1)]))
    assert any("중복" in s for s in bv.validate_results(m, [], [case(), case()]))
    assert any("미실행인데" in s for s in bv.validate_results(m, [], [case(status="not_run")]))
    cref = case(scenario="C-ref", rank_global=1029, observation_scope="all_banks", status="reference")
    assert bv.validate_results(m, [], [cref]) == []


def test_check_cref_conditions():
    c = bv.bank_candidates(RAW, "070")
    ok = bv.check_cref(c, eval_scores(), {"data_version": "v1", "score_as_of": "per_transaction_before_t"}, "v1")
    assert ok.usable and ok.status == "reference"
    bad = bv.check_cref(c, eval_scores().head(3), {"data_version": "v0", "score_as_of": None}, "v1")
    assert not bad.usable and bad.status == "not_run" and len(bad.reasons) == 3


def test_check_b1_features():
    a = [4, 5, 6, 7, 8]
    good = pl.DataFrame({"tx_id": a, "b1_recv_unique_senders_24h": [0, 1, 2, 0, 5]})
    assert bv.check_b1_features(good, a) == []
    assert bv.check_b1_features(good.with_columns(pl.lit(1).alias("is_laundering")), a)
    assert bv.check_b1_features(good.head(4), a)
    assert bv.check_b1_features(good.with_columns(pl.col("b1_recv_unique_senders_24h") * -1), a)
    assert bv.check_b1_features(good.with_columns(pl.col("b1_recv_unique_senders_24h").cast(pl.Float64)), a)


def test_recorded_positive_counts_present():
    assert bv.RECORDED_POSITIVES["070"]["eval"] == sum(bv.RECORDED_POSITIVES["070"]["eval_daily"].values())
    assert bv.RECORDED_POSITIVES["012"]["eval"] == sum(bv.RECORDED_POSITIVES["012"]["eval_daily"].values())
