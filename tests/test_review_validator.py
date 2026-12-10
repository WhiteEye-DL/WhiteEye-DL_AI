"""심사 의견 검증기 · 모의 보고서 테스트 — 합성 사례만 사용(실제 데이터 없음)."""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from whiteeye.review import (CaseFacts, CriterionResult, RelatedTx, TxFact, build_report,  # noqa: E402
                             to_markdown, validate_opinion)


def _tx(i, ts, s, r, amt):
    return TxFact(f"TX{i}", ts, s, r, amt, "US Dollar", amt, "US Dollar", "ACH")


@pytest.fixture
def facts():
    return CaseFacts(
        case_id="C-0907-001",
        target=_tx(100, "2022-09-07 13:05", "A", "B", 12500.0),
        day="2022-09-07", score=3.21, rank_in_day=7,
        criteria=[CriterionResult(1, True, {"n_receivers": 4}, ("TX101", "TX102", "TX103")),
                  CriterionResult(2, True, {"recv_ratio": 0.92}, ("TX090",)),
                  CriterionResult(4, False, {"multiple": 1.4})],
        related=[RelatedTx(_tx(90, "2022-09-07 09:40", "Z", "A", 11500.0), "direct"),
                 RelatedTx(_tx(101, "2022-09-07 13:20", "A", "C", 3100.0), "direct"),
                 RelatedTx(_tx(102, "2022-09-07 14:02", "A", "D", 2950.0), "direct"),
                 RelatedTx(_tx(103, "2022-09-07 15:30", "A", "E", 3050.0), "direct")],
        aggregates={"sender_out_24h_total": 21600.0, "sender_in_24h_total": 11500.0},
    )


@pytest.fixture
def good():
    return {
        "case_id": "C-0907-001",
        "facts": [
            {"text": "TX100 은 2022-09-07 13:05 에 A 계좌에서 B 계좌로 12,500 달러를 보낸 거래입니다.",
             "refs": ["tx:TX100.timestamp", "tx:TX100.amount_paid", "tx:TX100.sender", "tx:TX100.receiver"]},
            {"text": "직전 TX90 에서 A 계좌가 11,500 달러를 받았고, 24시간 송금 합계는 21,600 달러입니다.",
             "refs": ["tx:TX90.amount_received", "agg:sender_out_24h_total"]},
        ],
        "criteria": [
            {"id": 1, "text": "24시간 안에 서로 다른 4곳으로 보냈습니다(팀 기준 3곳 이상).", "refs": ["crit:1.n_receivers"]},
            {"id": 2, "text": "받은 금액이 이번 송금액의 92% 입니다.", "refs": ["crit:2.recv_ratio"]},
        ],
        "citations": [
            {"doc_id": "특금법", "article": "제4조 제1항", "purpose": "보고 절차", "quote": ""},
            {"doc_id": "FFIEC_APPX_F", "purpose": "해외 참고 징후", "quote": ""},
        ],
        "additional_checks": ["B 계좌의 이후 거래와 고객 정보를 확인하세요."],
        "opinion": "추가 검토 권고",
    }


def test_good_passes(facts, good):
    r = validate_opinion(good, facts)
    assert r.ok, r.issues


def test_wrong_amount_unbound(facts, good):
    bad = copy.deepcopy(good)
    bad["facts"][0]["text"] = bad["facts"][0]["text"].replace("12,500", "13,700")
    assert "UNBOUND_NUMBER" in validate_opinion(bad, facts).codes()


def test_number_from_other_tx_is_misbound(facts, good):
    """입력에 있는 숫자라도 다른 거래의 값이면 잡는다: TX101 금액(3,100)을 TX100 금액처럼 씀."""
    bad = copy.deepcopy(good)
    bad["facts"][0]["text"] = bad["facts"][0]["text"].replace("12,500", "3,100")
    r = validate_opinion(bad, facts)
    assert "MISBOUND_NUMBER" in r.codes()
    assert any("TX101" in i.message for i in r.issues)


def test_tx_id_must_be_linked(facts, good):
    bad = copy.deepcopy(good)
    bad["facts"][0]["text"] += " TX102 와 같은 계좌입니다."
    assert "TX_NOT_LINKED" in validate_opinion(bad, facts).codes()


def test_invented_tx_id(facts, good):
    bad = copy.deepcopy(good)
    bad["facts"][0]["text"] += " TX999 도 관련됩니다."
    assert "UNKNOWN_TX_ID" in validate_opinion(bad, facts).codes()


def test_wrong_time(facts, good):
    bad = copy.deepcopy(good)
    bad["facts"][0]["text"] = bad["facts"][0]["text"].replace("13:05", "13:50")
    assert "DATETIME_MISMATCH" in validate_opinion(bad, facts).codes()


def test_unknown_ref(facts, good):
    bad = copy.deepcopy(good)
    bad["facts"][0]["refs"].append("tx:TX555.amount_paid")
    assert "UNKNOWN_REF" in validate_opinion(bad, facts).codes()


def test_unmet_criterion(facts, good):
    bad = copy.deepcopy(good)
    bad["criteria"].append({"id": 4, "text": "평소보다 금액이 크게 늘었습니다.", "refs": []})
    assert "CRITERION_NOT_MET" in validate_opinion(bad, facts).codes()


def test_criterion_threshold_only_in_its_own_statement(facts, good):
    """'5배'는 기준 ④ 문장에서만 팀 정의 수치로 허용 — 사실 문장에 쓰면 근거 없는 숫자."""
    bad = copy.deepcopy(good)
    bad["facts"][1]["text"] += " 평소의 5배입니다."
    assert "UNBOUND_NUMBER" in validate_opinion(bad, facts).codes()


def test_percent(facts, good):
    bad = copy.deepcopy(good)
    bad["criteria"][1]["text"] = "받은 금액이 이번 송금액의 95% 입니다."
    assert "UNBOUND_NUMBER" in validate_opinion(bad, facts).codes()


def test_citations(facts, good):
    bad = copy.deepcopy(good)
    bad["citations"] = [
        {"doc_id": "특금법", "article": "제99조", "purpose": "보고 절차"},
        {"doc_id": "없는문서", "purpose": "참고"},
        {"doc_id": "FATF_PML_2018", "purpose": "법적 근거"},
        {"doc_id": "FATF_EGMONT_TBML_2021", "purpose": "참고", "quote": "원문 문장"},
    ]
    codes = validate_opinion(bad, facts).codes()
    for c in ("CITATION_UNKNOWN_ARTICLE", "CITATION_UNKNOWN_DOC", "FOREIGN_AS_LEGAL_BASIS", "VERBATIM_NOT_ALLOWED"):
        assert c in codes


def test_assertive_and_label_leak(facts, good):
    bad = copy.deepcopy(good)
    bad["additional_checks"] = ["이 거래는 자금세탁입니다.", "is_laundering 값이 1 입니다."]
    codes = validate_opinion(bad, facts).codes()
    assert "ASSERTIVE" in codes and "LABEL_LEAK" in codes


def test_schema_and_case(facts, good):
    bad = copy.deepcopy(good)
    del bad["citations"]
    assert "SCHEMA_MISSING" in validate_opinion(bad, facts).codes()
    bad = copy.deepcopy(good)
    bad["case_id"], bad["opinion"] = "C-X", "자금세탁 확정"
    codes = validate_opinion(bad, facts).codes()
    assert "CASE_ID_MISMATCH" in codes and "OPINION_LABEL" in codes


def test_casefacts_rejects_labels():
    with pytest.raises(ValueError):
        CaseFacts("c", _tx(1, "2022-09-07 00:00", "A", "B", 1.0), "2022-09-07", aggregates={"is_laundering": 1})


def test_report(facts, good):
    rep, res = build_report(facts, narrative=good["facts"], extra_checks=good["additional_checks"],
                            author="담당자1", reviewer="보고책임자")
    assert res.ok, res.issues
    assert rep["4_거래_내용"]["거래 ID"] == "TX100"
    assert [c["번호"] for c in rep["5_의심_근거"]["해당 심사 기준"]] == [1, 2]   # 해당하지 않는 ④는 빠짐
    md = to_markdown(rep)
    assert "모의 양식" in md and "TX101" in md


def test_report_role_conflict(facts):
    _, res = build_report(facts, author="담당자1", reviewer="담당자1")
    assert "ROLE_CONFLICT" in res.codes()
