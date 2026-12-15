"""은행 시야(view_bank) — 「070 은행」을 근거 없는 숫자로 막지 않는다.

BE는 070 은행이 보는 거래만으로 CaseFacts를 만들고 `view_bank: "070"`을 붙인다(공통 명세 §7-1).
관측 범위 문장(「070 은행에서 상대 계좌의 앞 거래를 확인할 수 없음」)의 070은 사례 값이지 LLM이 만든 숫자가 아니다.
전에는 「NNN번 은행」만 은행 번호로 봐서 「070 은행」이 UNBOUND_NUMBER로 숨겨졌다(BE test_C4 xfail).

- 거래 사례는 tests/fixtures/validator_cases/cases.json 의 합성 값(지어낸 거래 ID · 계좌)만 쓴다.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from whiteeye.review import CaseFacts, validate_opinion  # noqa: E402

FIX = ROOT / "tests/fixtures/validator_cases"
SCOPE = "③ 연쇄 이동: 070 은행에서 상대 계좌의 앞 거래를 확인할 수 없음"


def c1(view_bank=None) -> CaseFacts:
    d = json.loads((FIX / "cases.json").read_text("utf-8"))["cases"]["C1"]
    if view_bank is not None:
        d = {**d, "view_bank": view_bank}
    return CaseFacts.from_dict(d)


def run(cf, **patch):
    t = cf.target
    op = {"case_id": cf.case_id,
          "facts": [{"text": f"TX{t.tx_id}은 {t.sender} 계좌에서 {t.receiver} 계좌로 보낸 거래입니다.",
                     "refs": [f"tx:{t.tx_id}.sender", f"tx:{t.tx_id}.receiver"]}],
          "inferences": [], "criteria": [],
          "citations": [{"doc_id": "FFIEC_APPX_F", "purpose": "해외 참고 징후(법적 근거 아님)"}],
          "missing_info": [], "additional_checks": [], "ai_recommendation": "recommend_investigation",
          "generator": {"mode": "mock"}}
    for k, v in patch.items():
        op[k] = op[k] + v if isinstance(op.get(k), list) else v
    return validate_opinion(op, cf)


def test_case_facts_keep_view_bank():
    assert c1("070").view_bank == "070"
    assert c1().view_bank is None


@pytest.mark.parametrize("text", [
    SCOPE,
    "070은행에서 보이는 거래만으로 셌습니다.",
    "070번 은행에서 보이는 거래만으로 셌습니다.",
    "이 사례는 070 은행 관측 범위의 거래만 씁니다.",
])
def test_view_bank_number_passes(text):
    r = run(c1("070"), missing_info=[text])
    assert r.ok and r.issues == [], [i.to_dict() for i in r.issues]


def test_view_bank_also_ok_in_checks():
    assert run(c1("070"), additional_checks=["070 은행 밖 거래는 다른 은행에 확인을 요청하세요."]).ok


def test_other_bank_number_still_blocked():
    r = run(c1("070"), missing_info=["071 은행에서 상대 계좌의 앞 거래를 확인할 수 없음"])
    assert not r.ok
    assert "ATTR_MISMATCH" in r.codes(), [i.to_dict() for i in r.issues]


def test_without_view_bank_070_is_not_a_case_bank():
    """전체 시야 사례(view_bank 없음)에 070 은행을 쓰면 여전히 막힌다"""
    assert not run(c1(), missing_info=[SCOPE]).ok


@pytest.mark.parametrize("text,bad", [
    ("TX4995는 904 은행 계좌로 보낸 거래입니다.", False),     # 「번」 없이도 계좌 은행이면 통과
    ("TX4995는 905 은행 계좌로 보낸 거래입니다.", True),      # 다른 거래의 은행
])
def test_account_bank_without_beon(text, bad):
    r = run(c1(), facts=[{"text": text, "refs": ["tx:4995.receiver"]}])
    assert ("ATTR_MISMATCH" in r.codes()) is bad and r.ok is (not bad), [i.to_dict() for i in r.issues]


def test_leading_zero_matches_account_bank():
    """070 시야 원본 은행 문자열은 '070', 계좌 앞자리는 '70'일 수 있다 — 같은 은행으로 본다"""
    assert run(c1("70"), missing_info=["070 은행에서 보이는 거래만으로 셌습니다."]).ok


@pytest.mark.parametrize("view_bank,text", [
    ("012", "0012 은행에서 보이는 거래만으로 셌습니다."),   # 원본에 012와 0012가 따로 있다
    ("0012", "012 은행에서 보이는 거래만으로 셌습니다."),
    ("070", "70 은행에서 보이는 거래만으로 셌습니다."),     # 원본 문자열 시야에서 0을 뺀 번호는 다른 은행
])
def test_raw_bank_ids_keep_leading_zero(view_bank, text):
    r = run(c1(view_bank), missing_info=[text])
    assert not r.ok and "ATTR_MISMATCH" in r.codes(), [i.to_dict() for i in r.issues]



@pytest.mark.parametrize("written,known,same", [
    ("070", "070", True),
    ("70", "070", False),      # 원본 문자열 '070'과 '70'은 다른 은행으로 본다
    ("0012", "012", False),    # HI-Small에 012와 0012가 따로 있다
    ("070", "70", True),       # 정수로 바꾼 계좌 키 앞자리('70')에는 앞자리 0을 무시
    ("0070", "70", True),
    ("071", "70", False),
])
def test_same_bank_rule(written, known, same):
    from whiteeye.review.validate import _same_bank
    assert _same_bank(written, known) is same
