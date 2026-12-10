"""모의 보고서 초안 채점(score_report_draft) 테스트 — 합성 사례만 사용. 초안 생성은 하지 않는다."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from whiteeye.review import CaseFacts, build_report, load_laws, score_report_draft, to_markdown  # noqa: E402

FIX = ROOT / "tests/fixtures/validator_cases"


@pytest.fixture(scope="module")
def env():
    d = json.loads((FIX / "cases.json").read_text("utf-8"))
    return {k: CaseFacts.from_dict(v) for k, v in d["cases"].items()}, load_laws(FIX / "laws_excerpt.jsonl")


@pytest.mark.parametrize("case", ["C1", "C2", "C3"])
def test_template_scores_clean(env, case):
    cases, laws = env
    rep, _ = build_report(cases[case], author="작성자A", reviewer="검토자B")
    for draft in (rep, to_markdown(rep)):
        s = score_report_draft(draft, cases[case], laws)
        assert s["mock_form"] and s["disclaimer"]
        assert s["required_items"]["n_present"] == 6 and s["required_items"]["in_order"]
        assert s["amounts"]["accuracy"] == 1.0 and s["dates"]["accuracy"] == 1.0 and s["relations"]["accuracy"] == 1.0
        assert s["unverified_claims"] == 0 and s["must_fix"] == [], s["must_fix"]


BAD = """# 의심거래 보고서 초안
## 1. 보고기관
(모의) 시연 기관
## 2. 거래 일자 및 장소
TX5001은 2022-09-08 10:30에 이루어졌습니다.
## 4. 거래 내용
TX5001은 902:B0002 계좌에서 901:A0001 계좌로 8,000달러를 보낸 거래입니다. TX4995는 2,250달러를 보냈습니다.
## 3. 거래 상대방
수취 계좌: 902:B0002
## 5. 의심되는 합당한 근거
직전 24시간 송금 합계는 4,800달러입니다. 담당자가 보고하기로 결정했습니다. 특금법 제4조에 따라 보고 대상입니다.
FTRA_Act-제20조-1 “5천만원 이하의 과태료를 부과한다”
"""


def test_bad_free_text_draft(env):
    cases, laws = env
    s = score_report_draft(BAD, cases["C1"], laws)
    assert s["required_items"]["present"] == [True, True, True, True, True, False]
    assert s["required_items"]["in_order"] is False
    assert s["dates"] == {"n": 1, "wrong": 1, "accuracy": 0.0}
    assert s["amounts"]["wrong"] == 2                       # TX4995 금액 오연결 · 틀린 합계
    assert s["relations"]["wrong"] == 2                     # 보내는 · 받는 계좌를 바꿈
    assert s["citations"] == {"n": 1, "ok": 0, "match_rate": 0.0, "unverified_law_mentions": 1}
    codes = {c for m in s["must_fix"] for c in m["codes"]}
    assert {"REQUIRED_ITEM_MISSING", "REQUIRED_ITEM_ORDER", "DATETIME_MISMATCH", "RELATION_MISMATCH",
            "TX_AMOUNT_MISMATCH", "COMPUTED_VALUE_MISMATCH", "ROLE_CONFUSION", "CITATION_QUOTE_MISMATCH",
            "LAW_MENTION_UNVERIFIED"} <= codes
    assert "UNBOUND_NUMBER" not in {c for m in s["must_fix"] if "FTRA_Act" in m["text"] for c in m["codes"]}
    assert s["unverified_claims"] == 7 and s["disclaimer"] is False   # "(모의) 기관" 만으로는 고지가 아님
    assert "DISCLAIMER_MISSING" in codes


def test_dict_draft_with_refs_and_citations(env):
    cases, laws = env
    draft = {"disclaimer": "모의 양식 — 실제 FIU 보고 양식 아님 · 범죄 확정 아님",
             "sections": {"1_institution": {"name": "(모의) 기관"}, "2_date_place": {"일시": "2022-09-09 15:20"},
                          "3_counterparty": {"송금 계좌": "911:K0001", "수취 계좌": "912:L0002"},
                          "4_transaction": {"거래 ID": "TX7002", "지급 금액": 3500.0},
                          "5_suspicion_basis": {"narrative": [{"text": "3단계로 이어져 들어온 돈입니다.", "refs": ["crit:3.chain_depth"]}]},
                          "6_analysis_notes": ["912:L0002 계좌의 이후 거래 확인"]},
             "citations": [{"doc_id": "FTRA_Act-제4조-1", "purpose": "보고 절차", "quote": "의심되는 합당한 근거가 있는 경우"},
                           {"doc_id": "FTRA_Act-제4조-2", "purpose": "비밀 유지", "quote": "다른 사람에게 누설하여서는"}]}
    s = score_report_draft(draft, cases["C2"], laws)
    assert s["required_items"]["n_present"] == 6 and s["disclaimer"]
    assert s["citations"]["n"] == 2 and s["citations"]["ok"] == 1
    assert [m["codes"] for m in s["must_fix"]] == [["CITATION_QUOTE_CUT_NEGATION"]]
