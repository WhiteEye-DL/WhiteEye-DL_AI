"""공통 평가기 검증 — 손으로 계산할 수 있는 작은 합성 예제."""
import numpy as np
import polars as pl
import pytest
from sklearn.metrics import average_precision_score

import whiteeye.evaluate as ev


def frame(y, day, tx_id=None, **extra):
    n = len(y)
    d = {"tx_id": tx_id if tx_id is not None else list(range(n)), "day": day, "is_laundering": y}
    d.update(extra)
    return pl.DataFrame(d)


def test_tie_break_by_tx_id():
    s = np.array([0.5, 0.9, 0.5, 0.5])
    tie = np.array([30, 1, 10, 20])
    assert ev.rank_order(s, tie).tolist() == [1, 2, 3, 0]


def test_daily_topk_hand_computed():
    # day0: 점수 0.9(양),0.8(음),0.1(양) / day1: 0.7(음),0.6(양)
    y = [1, 0, 1, 0, 1]
    s = [0.9, 0.8, 0.1, 0.7, 0.6]
    day = [0, 0, 0, 1, 1]
    sel = ev.selected_mask(np.array(s), np.arange(5), np.array(day), 1, "daily")
    assert sel.tolist() == [True, False, False, True, False]
    r = ev.at_k(np.array(y), sel)
    assert r == {"reviewed": 2, "hits": 1, "precision": 0.5, "recall": 1 / 3}
    # K 가 그날 거래 수보다 크면 그날 전부
    sel3 = ev.selected_mask(np.array(s), np.arange(5), np.array(day), 3, "daily")
    assert sel3.all()


def test_global_topk_and_tie():
    y = np.array([0, 1, 1, 0])
    s = np.array([0.5, 0.5, 0.5, 0.1])
    # 동점 3개 중 tx_id 가 작은 2개(0,1) 선택 → 적중 1
    sel = ev.selected_mask(s, np.array([0, 1, 2, 3]), None, 2, "global")
    assert sel.tolist() == [True, True, False, False]
    assert ev.at_k(y, sel)["hits"] == 1
    # tx_id 순서를 바꾸면 결과도 결정적으로 바뀜
    sel2 = ev.selected_mask(s, np.array([9, 1, 2, 3]), None, 2, "global")
    assert sel2.tolist() == [False, True, True, False]


def test_ap_matches_sklearn():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.05).astype(int)
    s = rng.random(2000) + y * 0.3
    assert ev.ap_auc(y, s)["average_precision"] == pytest.approx(average_precision_score(y, s))


def test_best_f1_threshold_respects_ties():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.5, 0.5, 0.1])
    thr = ev.best_f1_threshold(y, s)
    # thr=0.9: P=1,R=.5,F1=.667 / thr=0.5: P=2/3,R=1,F1=.8 → 0.5
    assert thr == 0.5
    m = ev.threshold_metrics(y, s, thr)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 0)
    assert m["f1"] == pytest.approx(0.8)


def test_reviews_for_recall():
    y = np.array([1, 0, 0, 1, 0, 1])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1])
    r = ev.reviews_for_recall_global(y, s, np.arange(6), [0.3, 0.5, 0.7, 1.0])
    # 순위상 양성 위치 1,4,6 → R=.3 → 1건, .5 → 2번째 양성 → 4건, .7 → 3번째 → 6건
    assert r == {"0.3": 1, "0.5": 4, "0.7": 6, "1.0": 6}


def test_daily_k_for_recall():
    # day0 양성의 그날 순위 1, 3 / day1 양성 순위 2
    y = np.array([1, 0, 1, 0, 1])
    s = np.array([0.9, 0.8, 0.1, 0.7, 0.6])
    day = np.array([0, 0, 0, 1, 1])
    r = ev.daily_k_for_recall(y, s, np.arange(5), day, [0.3, 0.6, 1.0])
    assert r == {"0.3": 1, "0.6": 2, "1.0": 3}
    # 검증: 그 K 로 실제 재현율이 목표 이상
    for tgt, k in r.items():
        sel = ev.selected_mask(s, np.arange(5), day, k, "daily")
        assert ev.at_k(y, sel)["recall"] >= float(tgt)


def test_group_metrics():
    f = frame([1, 1, 0, 1, 1], [0, 0, 0, 1, 1],
              group_id=[7, 7, 7, 8, None], pattern_type=["FAN-IN", "FAN-IN", "FAN-IN", "CYCLE", None],
              group_size=[3, 3, 3, 1, None], first_seen_group=[False, False, False, True, None])
    sel = np.array([False, False, True, False, True])  # 그룹 7 은 음성 거래가 선택되어 발견, 그룹 8 미발견
    g = ev.group_metrics(f, sel, [1, 3, 6, 1_000_000])
    assert g["n_groups"] == 2 and g["group_discovery_rate"] == 0.5
    assert g["first_seen_groups"] == {"groups": 1, "found": 0, "rate": 0.0}
    assert g["ungrouped_positives"] == {"pos": 1, "hits": 1, "recall": 1.0}
    byt = {r["pattern_type"]: r for r in g["recall_by_pattern_type"]}
    assert byt["FAN-IN"]["recall"] == 0.0 and byt[ev.UNGROUPED]["recall"] == 1.0


def test_fp_fn_breakdown():
    f = frame([1, 0, 1, 0], [0, 0, 0, 0], payment_format=["ACH", "ACH", "Wire", "Wire"])
    b = ev.fp_fn_breakdown(f, np.array([True, True, False, False]), ["payment_format"])
    d = {r["v"]: r for r in b["payment_format"]}
    assert (d["ACH"]["fp"], d["ACH"]["fn"], d["Wire"]["fp"], d["Wire"]["fn"]) == (1, 0, 0, 1)


def test_account_level():
    f = frame([0, 1, 0, 0], [0, 0, 1, 1], src=[5, 5, 6, 7], dst=[9, 9, 9, 9])
    a = ev.account_frame(f, np.array([0.1, 0.2, 0.9, 0.3]), "src", "max")
    d = {r["account"]: r for r in a.to_dicts()}
    assert d[5]["y"] == 1 and d[5]["score"] == pytest.approx(0.2) and d[6]["score"] == pytest.approx(0.9)


def test_miss_overlap():
    f = frame([1, 1, 1, 0], [0, 0, 0, 0])
    m = ev.miss_overlap(f, {"a": np.array([0.9, 0.1, 0.2, 0.5]), "b": np.array([0.1, 0.9, 0.2, 0.5])}, 1, "global")
    assert m["missed"] == {"a": 2, "b": 2} and m["missed_by_all"] == 1
    assert m["pairwise"][0]["both_missed"] == 1


def test_input_validation():
    f = frame([1, 0], [0, 0])
    with pytest.raises(ValueError):
        ev.evaluate(f, [0.1, np.nan])
    with pytest.raises(ValueError):
        ev.evaluate(f, [0.1])
    with pytest.raises(ValueError):
        ev.evaluate(frame([1, 0], [0, 0], tx_id=[3, 3]), [0.1, 0.2])


def test_evaluate_end_to_end_and_markdown():
    rng = np.random.default_rng(1)
    n = 5000
    y = (rng.random(n) < 0.01).astype(int)
    f = frame(y.tolist(), (np.arange(n) // 1000).tolist(), src=rng.integers(0, 300, n).tolist(),
              dst=rng.integers(0, 300, n).tolist(), payment_format=rng.choice(["ACH", "Wire"], n).tolist())
    s = rng.random(n) + y
    cfg = ev.EvalConfig(k_list=[10, 50], k_default=50)
    rep = ev.evaluate(f, s, cfg)
    assert rep["at_k"]["50"]["daily"]["reviewed"] == 250
    assert rep["at_k"]["50"]["global"]["reviewed"] == 50
    assert len(rep["daily"]) == 5
    assert "AP" in rep["headline"]
    md = ev.to_markdown(rep, "합성")
    assert "일별 P@K" in md
    # 순서를 섞어도 같은 결과(결정성)
    p = rng.permutation(n)
    rep2 = ev.evaluate(f[p], s[p], cfg)
    assert rep2["at_k"] == rep["at_k"] and rep2["average_precision"] == pytest.approx(rep["average_precision"])
