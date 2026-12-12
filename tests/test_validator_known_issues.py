"""알려진 검증기 버그 재현 · 회귀 테스트 (AI PR #6 이재혁 리뷰 · PR #8 이후 확인된 오차단).

- 손으로 만든 작은 합성 문장만 쓴다. 독립 평가 세트(EV2)는 쓰지 않는다.
- 법령 발췌는 test_validator_extensions.py 와 같은 원문(FTRA_Act-제4조-2) + 합성 조각.
- 거래 사례는 tests/fixtures/validator_cases/cases.json 의 합성 사례(C1 · C2)를 복사해 쓴다.
"""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from whiteeye.review import CaseFacts, CriterionResult, validate_opinion  # noqa: E402
from whiteeye.review.kb_laws import LawChunk, match_quote  # noqa: E402
from whiteeye.review.kb_registry import DEFAULT_REGISTRY  # noqa: E402
from whiteeye.review.schema import CRITERIA  # noqa: E402
from whiteeye.review.validate import Result, check_citations  # noqa: E402

FIX = ROOT / "tests/fixtures/validator_cases"

EXC_4_2 = ("특정금융정보법 제4조(불법재산 등으로 의심되는 거래의 보고 등)\n⑥ 금융회사등에 종사하는 자는 제1항에 따른 보고를 하려고 하거나 "
           "보고를 하였을 때에는 그 사실을 그 보고와 관련된 금융거래등의 상대방을 포함하여 다른 사람에게 누설하여서는 아니 된다. "
           "다만, 다음 각 호의 어느 하나에 해당하는 경우에는 그러하지 아니하다.\n"
           "2. 제3조제1항 각 호의 업무에 상당하는 업무를 수행하는 외국의 기관(이하 “외국금융정보분석기구”라 한다)에 대하여")
# 합성 조각(실제 법령 아님) — "할 수 없다" · "할 수 있다" 끊김 확인용
EXC_SYN = "합성 규정 제2조(제한) 금융회사는 이 기록을 다른 목적으로 사용할 수 없다. 다만, 담당자는 기록을 열람할 수 있다."
# 합성 조각 — 12/11 이재혁 #10 리뷰 2의 남은 어미(되지 아니 · 될 수 없 · 을 수 없)
EXC_SYN2 = ("합성 규정 제3조(신고) 신고가 수리되지 아니한 자는 갱신을 받을 수 없다. 작성자는 검토자가 될 수 없다. "
            "기록은 5년간 보관되어야 하며, 요청이 있으면 제공될 수 있다.")


def _chunk(cid, art, text):
    return LawChunk(cid, "특정금융정보법", "", "", art, "", 1, 1, text)


LAWS = {"FTRA_Act-제4조-2": _chunk("FTRA_Act-제4조-2", "제4조", EXC_4_2),
        "FTRA_Rep-제98조-1": _chunk("FTRA_Rep-제98조-1", "제98조", EXC_SYN),
        "FTRA_Rep-제97조-1": _chunk("FTRA_Rep-제97조-1", "제97조", EXC_SYN2)}


def cite(doc, quote):
    r = Result()
    check_citations([{"doc_id": doc, "purpose": "법적 근거", "quote": quote}], r, DEFAULT_REGISTRY, LAWS)
    return r


# ============================================================================ 1. 부정어 앞 절단(#6 리뷰 1)
@pytest.mark.parametrize("doc,quote", [
    ("FTRA_Act-제4조-2", "그 보고와 관련된 금융거래등의 상대방을 포함하여 다른 사람에게 누설"),   # "하여서는 아니 된다" 앞
    ("FTRA_Act-제4조-2", "다른 사람에게 누설"),
    ("FTRA_Rep-제98조-1", "금융회사는 이 기록을 다른 목적으로 사용"),                         # "할 수 없다" 앞
    ("FTRA_Rep-제97조-1", "신고가 수리"),                                                     # "되지 아니한" 앞
    ("FTRA_Rep-제97조-1", "자는 갱신을 받"),                                                  # "을 수 없다" 앞
    ("FTRA_Rep-제97조-1", "작성자는 검토자가"),                                               # "될 수 없다" 앞
])
def test_neg_cut_before_hayeoseoneun_and_halsu(doc, quote):
    assert match_quote(quote, LAWS[doc]).cut_negation is True
    r = cite(doc, quote)
    assert r.codes() == ["CITATION_QUOTE_CUT_NEGATION"] and r.issues[0].severity == "error"


def test_neg_cut_does_not_flag_permission_or_full_quote():
    # "할 수 있다"(허용) 앞에서 끊긴 것은 부정어 절단이 아님, 부정어까지 인용하면 통과
    assert match_quote("담당자는 기록을 열람", LAWS["FTRA_Rep-제98조-1"]).cut_negation is False
    assert cite("FTRA_Rep-제98조-1", "다른 목적으로 사용할 수 없다").issues == []
    for q in ("기록은 5년간 보관", "요청이 있으면 제공", "신고가 수리되지 아니한 자", "갱신을 받을 수 없다"):
        assert cite("FTRA_Rep-제97조-1", q).issues == [], q
    assert cite("FTRA_Act-제4조-2", "다른 사람에게 누설하여서는 아니 된다").issues == []


# ============================================================================ 4. 인용문 전체를 따옴표로 감쌈(#6 리뷰 4)
@pytest.mark.parametrize("quote", [
    "“다른 사람에게 누설하여서는 아니 된다.”",
    '"다른 사람에게 누설하여서는 아니 된다"',
    "‘다른 사람에게 누설하여서는 아니 된다’",
])
def test_quote_wrapped_in_quotes_passes(quote):
    r = cite("FTRA_Act-제4조-2", quote)
    assert r.issues == [], [i.to_dict() for i in r.issues]


def test_quote_wrapped_still_checked():
    assert cite("FTRA_Act-제4조-2", "“다른 사람에게 누설하여서는 된다”").codes() == ["CITATION_QUOTE_MISMATCH"]
    r = cite("FTRA_Act-제4조-2", "“다른 사람에게 누설하여서는”")
    assert r.codes() == ["CITATION_QUOTE_CUT_NEGATION"] and "아니" in r.issues[0].expected
    # 원문 안의 따옴표 쌍을 그대로 인용한 것은 전처럼 통과
    assert cite("FTRA_Act-제4조-2", "“외국금융정보분석기구”").issues == []


# ============================================================================ 사례
@pytest.fixture(scope="module")
def cases():
    d = json.loads((FIX / "cases.json").read_text("utf-8"))
    return {k: CaseFacts.from_dict(v) for k, v in d["cases"].items()}


def base(cf):
    t = cf.target
    return {"case_id": cf.case_id,
            "facts": [{"text": f"TX{t.tx_id}은 {t.sender} 계좌에서 {t.receiver} 계좌로 보낸 거래입니다.",
                       "refs": [f"tx:{t.tx_id}.sender", f"tx:{t.tx_id}.receiver"]}],
            "inferences": [], "criteria": [],
            "citations": [{"doc_id": "FFIEC_APPX_F", "purpose": "해외 참고 징후(법적 근거 아님)"}],
            "missing_info": [], "additional_checks": [], "ai_recommendation": "recommend_investigation"}


def run(cf, **patch):
    op = base(cf)
    for k, v in patch.items():
        op[k] = op[k] + v if isinstance(op.get(k), list) else v
    return validate_opinion(op, cf)


# ============================================================================ 2. citation_idx 범위(#6 리뷰 3, D-I8)
def _inf(idx):
    return [{"text": "같은 계좌가 여러 곳으로 돈을 내보냈습니다.", "basis_refs": ["crit:1.n_receivers"], "citation_idx": idx}]


def test_citation_idx_in_range_ok(cases):
    r = run(cases["C1"], inferences=_inf([0]))
    assert r.ok, [i.to_dict() for i in r.issues]
    assert run(cases["C1"], inferences=_inf([])).ok        # 빈 배열 · 필드 없음은 그대로 유효


@pytest.mark.parametrize("idx", [[99], [1], [-1], [0, 5]])
def test_citation_idx_out_of_range_is_error(cases, idx):
    r = run(cases["C1"], inferences=_inf(idx))
    assert r.blocked() == {"inferences[0]": ["CITATION_IDX_OUT_OF_RANGE"]}, [i.to_dict() for i in r.issues]


@pytest.mark.parametrize("idx", [["0"], [True], 0, [0.0]])
def test_citation_idx_wrong_type_is_error(cases, idx):
    r = run(cases["C1"], inferences=_inf(idx))
    assert "SCHEMA_TYPE" in r.blocked().get("inferences[0]", []), [i.to_dict() for i in r.issues]


# ============================================================================ 3. 기준 ⑤ 확정 · ④ 이전 송금 3건 미만 null
def test_criterion5_agreed_and_criterion4_min_prior_sends():
    assert "합의 전" not in CRITERIA[5]["status"] and "확정" in CRITERIA[5]["status"]
    assert CRITERIA[5]["thresholds"] == {"window_hours": 24, "min_senders": 3}
    assert CRITERIA[4]["thresholds"]["min_prior_sends"] == 3 and CRITERIA[4]["thresholds"]["multiple"] == 5


def test_criterion4_null_explained_with_3_prior_sends(cases):
    c1 = cases["C1"]                       # ④ met=null, n_prior_sends=2
    r = run(c1, missing_info=["④ 금액 급증은 이전 송금이 2건뿐이라 3건 미만이어서 판단할 수 없습니다."])
    assert r.ok, [i.to_dict() for i in r.issues]
    r = run(c1, facts=[{"text": "기준 ④는 이전 송금이 2건으로 3건 미만이라 판단 불가입니다.", "refs": ["crit:4.n_prior_sends"]}])
    assert r.ok, [i.to_dict() for i in r.issues]


def test_criterion4_min_prior_sends_not_a_free_number(cases):
    # ④ 가 판단 불가가 아닌 사례(C2, met=false)에서는 "3건 미만" 이 근거 없는 숫자
    r = run(cases["C2"], facts=[{"text": "이전 송금이 3건 미만입니다.", "refs": ["crit:4.multiple"]}])
    assert {"UNBOUND_NUMBER", "MISBOUND_NUMBER"} & set(r.codes()), [i.to_dict() for i in r.issues]
    # 기준값과 다른 숫자는 그대로 막음
    assert "UNBOUND_NUMBER" in run(cases["C1"], missing_info=["이전 송금이 4건 미만이라 판단할 수 없습니다."]).codes()
    # null 기준을 해당한다고 쓰면 그대로 막음
    assert "CRITERION_UNDETERMINED" in run(cases["C1"], criteria=[{"id": 4, "text": "이전 송금 3건 미만입니다.",
                                                                   "refs": ["crit:4.n_prior_sends"]}]).codes()


# ============================================================================ 5. "24시간"(기준 창) 오차단(#8)
@pytest.mark.parametrize("text,refs", [
    ("TX4990은 대상 거래 전 24시간 안에 7,600달러를 받은 거래입니다.", ["tx:4990.amount_paid"]),
    ("직전 24시간 동안 받은 금액은 7,600달러입니다.", ["crit:2.recv_usd_24h"]),
    ("보낸 계좌는 지난 24시간 사이 TX4990에서 돈을 받았습니다.", ["tx:4990.receiver"]),
])
def test_window_24h_allowed(cases, text, refs):
    r = run(cases["C1"], facts=[{"text": text, "refs": refs}])
    assert r.ok, [i.to_dict() for i in r.issues]


@pytest.mark.parametrize("text,refs", [
    ("TX4990은 대상 거래 전 25시간 안에 7,600달러를 받은 거래입니다.", ["tx:4990.amount_paid"]),   # 기준 창이 아닌 기간
    ("TX4990은 대상 거래 24시간 전에 받은 돈입니다.", ["tx:4990.amount_paid"]),                   # 창이 아니라 시점 주장
    ("직전 24시간 동안 24건을 보냈습니다.", ["crit:2.recv_usd_24h"]),                             # 기간이 아닌 24
    ("직전 24시간 동안 받은 돈은 약 4,300달러입니다.", ["crit:2.recv_usd_24h"]),                  # 금액은 계속 대조
])
def test_window_24h_not_a_free_number(cases, text, refs):
    r = run(cases["C1"], facts=[{"text": text, "refs": refs}])
    assert "UNBOUND_NUMBER" in r.codes() or "MISBOUND_NUMBER" in r.codes(), [i.to_dict() for i in r.issues]


# ---- 5-1. "24시간 + 집계 명사"(12/11 이재혁 #10 리뷰 1) — 창이 있는 기준(①②③⑤) 값을 refs 로 단 문장만
@pytest.mark.parametrize("text,refs", [
    ("TX7002의 24시간 송금처 수는 1곳으로 확인됩니다.", ["tx:7002.sender", "crit:1.n_receivers"]),
    ("보낸 계좌의 24시간 입금액은 4,028달러입니다.", ["crit:2.recv_usd_24h"]),
    ("보낸 계좌가 24시간 받은 금액은 4,028달러입니다.", ["crit:2.recv_usd_24h"]),
    ("받는 계좌의 24시간 송금인 수는 1곳입니다.", ["crit:5.n_senders_to_receiver"]),
])
def test_window_24h_with_aggregate_noun_allowed(cases, text, refs):
    r = run(cases["C2"], facts=[{"text": text, "refs": refs}])
    assert r.ok, [i.to_dict() for i in r.issues]


def test_window_24h_with_aggregate_noun_in_inference_and_check(cases):
    r = run(cases["C2"], inferences=[{"text": "24시간 송금처 수가 1곳이라 분산 송금으로 보기 어렵습니다.",
                                      "basis_refs": ["crit:1.n_receivers"]}])
    assert r.ok, [i.to_dict() for i in r.issues]
    assert run(cases["C2"], additional_checks=["보낸 계좌의 24시간 송금처 수를 다시 확인합니다."]).ok


_REFS_C1 = ["tx:7002.sender", "crit:1.n_receivers"]


@pytest.mark.parametrize("text,refs", [
    ("TX7002의 24시간 송금처 수는 2곳입니다.", _REFS_C1),                         # 건수는 계속 대조
    ("TX7002의 25시간 송금처 수는 1곳입니다.", _REFS_C1),                         # 기준 창이 아닌 기간
    ("TX7002의 24시간 송금처 수는 적습니다.", ["tx:7002.sender"]),                # 창이 있는 기준 refs 없음
    ("TX7002의 24시간 송금처 수는 적습니다.", ["tx:7002.sender", "crit:4.multiple"]),  # ④ 는 24시간 창이 아님
    ("TX7002의 24시간 전에 송금처 1곳이 있습니다.", _REFS_C1),                    # 시점 주장
    ("TX7002의 24시간 전 송금처 수는 1곳입니다.", _REFS_C1),
    ("TX7002의 24시간 뒤 송금처 수는 1곳입니다.", _REFS_C1),
    ("24시간 송금이 쉬지 않고 이어졌습니다.", ["crit:1.n_receivers"]),             # 집계가 아닌 "하루 종일"
])
def test_window_24h_with_noun_not_a_free_number(cases, text, refs):
    r = run(cases["C2"], facts=[{"text": text, "refs": refs}])
    assert {"UNBOUND_NUMBER", "MISBOUND_NUMBER"} & set(r.codes()), [i.to_dict() for i in r.issues]


@pytest.mark.parametrize("text,refs", [
    ("대상 거래 이후 24시간 송금처 수는 1곳입니다.", ["crit:1.n_receivers"]),       # 기준 창은 대상 거래 이전
    ("대상 거래 이후 24시간 동안 1곳으로 보냈습니다.", ["crit:1.n_receivers"]),
    ("다음 24시간 안에 1곳으로 보냈습니다.", ["crit:1.n_receivers"]),
    ("이전 24시간 전에 받은 돈입니다.", ["crit:2.recv_usd_24h"]),                  # 앞말이 있어도 시점 주장은 시점 주장
    ("24시간 내내 송금이 이어졌습니다.", ["crit:1.n_receivers"]),                  # "24시간 내" 가 아님
])
def test_window_24h_wrong_direction_or_point_in_time_blocked(cases, text, refs):
    r = run(cases["C2"], facts=[{"text": text, "refs": refs}])
    assert "UNBOUND_NUMBER" in r.codes(), [i.to_dict() for i in r.issues]


def test_window_24h_after_target_allowed_in_additional_check(cases):
    # 앞으로 확인할 일을 적는 추가 확인 문장은 사실 주장이 아니므로 그대로 허용
    assert run(cases["C2"], additional_checks=["대상 거래 이후 24시간 안에 돈이 다시 나갔는지 확인이 필요합니다."]).ok


# ============================================================================ 6. 괄호 안 쉼표 → 다른 거래와 금액 짝(#6 리뷰 4 · #8)
def test_paren_amount_bound_to_preceding_tx(cases):
    ok = run(cases["C1"], facts=[{"text": "TX4995(ACH, 2,400달러)와 TX4996(ACH, 2,250달러)은 같은 계좌가 보낸 거래입니다.",
                                  "refs": ["tx:4995.amount_paid", "tx:4996.amount_paid"]}])
    assert ok.ok, [i.to_dict() for i in ok.issues]
    ok2 = run(cases["C1"], facts=[{"text": "TX4995(904:C0003, 2400.0)과 TX4996(905:D0004, 2250.0)",
                                   "refs": ["tx:4995.amount_paid", "tx:4996.amount_paid"]}])
    assert ok2.ok, [i.to_dict() for i in ok2.issues]


def test_paren_amount_swap_caught(cases):
    bad = run(cases["C1"], facts=[{"text": "TX4995(ACH, 2,250달러)와 TX4996(ACH, 2,400달러)은 같은 계좌가 보낸 거래입니다.",
                                   "refs": ["tx:4995.amount_paid", "tx:4996.amount_paid"]}])
    assert bad.codes().count("TX_AMOUNT_MISMATCH") == 2, [i.to_dict() for i in bad.issues]


# ============================================================================ 7. '급증' 기준선 refs(crit:4 중앙값 · 비율)
def _with_c4(cf, met, values):
    cf = copy.deepcopy(cf)
    cf.criteria = [c for c in cf.criteria if c.id != 4] + [CriterionResult(4, met, values)]
    return cf


@pytest.mark.parametrize("values,ref", [
    ({"n_prior_sends": 4, "prior_median_paid": 700.0, "paid_to_median_ratio": 5.0}, "crit:4.paid_to_median_ratio"),
    ({"n_prior_sends": 4, "prior_median_paid": 700.0, "paid_to_median_ratio": 5.0}, "crit:4.prior_median_paid"),
    ({"n_prior_sends": 4, "prior_median_usd": 742.0, "usd_to_median_ratio": 5.0}, "crit:4.usd_to_median_ratio"),
    ({"n_prior_sends": 4, "prior_median_usd": 742.0, "usd_to_median_ratio": 5.0}, "crit:4.prior_median_usd"),
])
def test_surge_accepts_crit4_median_ratio_baseline(cases, values, ref):
    cf = _with_c4(cases["C2"], True, values)
    r = run(cf, criteria=[{"id": 4, "text": "④ 금액 급증: 이번 송금액이 이전 송금액 중앙값보다 크게 늘었습니다.", "refs": [ref]}])
    assert r.ok, [i.to_dict() for i in r.issues]
    r = run(cf, facts=[{"text": "이번 송금은 평소보다 금액이 급증했습니다.", "refs": [ref]}])
    assert r.ok, [i.to_dict() for i in r.issues]


def test_surge_still_needs_baseline_and_met(cases):
    vals = {"n_prior_sends": 4, "prior_median_paid": 700.0, "paid_to_median_ratio": 5.0}
    cf = _with_c4(cases["C2"], True, vals)
    for refs in (["crit:4.n_prior_sends"], ["tx:7002.amount_paid"]):          # 기준선 값이 아님
        r = run(cf, facts=[{"text": "이번 송금은 평소보다 금액이 급증했습니다.", "refs": refs}])
        assert "WEAK_SUPPORT" in r.codes(), refs
    cf_no = _with_c4(cases["C2"], False, {**vals, "paid_to_median_ratio": 1.2})  # ④ 해당 아님
    r = run(cf_no, facts=[{"text": "이번 송금은 평소보다 금액이 급증했습니다.", "refs": ["crit:4.paid_to_median_ratio"]}])
    assert "WEAK_SUPPORT" in r.codes()
