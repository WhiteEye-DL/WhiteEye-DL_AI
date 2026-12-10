"""검증기 확장 테스트: 인용문 대조(A), 사실 · 판단 검사(B), 추적 정보(C), 평가 세트 실행(D).

- 법령 조각 원문은 공개 법령(저작권법 제7조 비보호)이며, 아래 짧은 발췌는 이재혁 laws.jsonl 의
  FTRA_Act-제20조-1 · FTRA_Act-제4조-2 에서 그대로 옮겼다(가운뎃점 U+318D · 굽은 따옴표 포함).
- 거래 사례는 tests/fixtures/validator_cases/cases.json 의 합성 값(지어낸 거래 ID · 금액)만 쓴다.
"""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from whiteeye.review import CaseFacts, annotate_opinion, validate_opinion  # noqa: E402
from whiteeye.review.kb_laws import LawChunk, match_quote, quote_in_chunk  # noqa: E402
from whiteeye.review.kb_registry import DEFAULT_REGISTRY  # noqa: E402
from whiteeye.review.validate import Result, check_citations  # noqa: E402

FIX = ROOT / "tests/fixtures/validator_cases"

# --- 실제 조각 발췌 (원문 그대로) ---------------------------------------------------------------
EXC_20 = ("특정금융정보법 제20조(과태료) ① 다음 각 호의 어느 하나에 해당하는 자에게는 1억원 이하의 과태료를 부과한다.\n"
          "1. 제5조제1항을 위반하여 같은 항 각 호에 따른 조치를 하지 아니한 자\n"
          "4. 제15조제1항부터 제3항까지 또는 제6항에 따른 명령ㆍ지시ㆍ검사에 따르지 아니하거나 이를 거부ㆍ방해 또는 기피한 자\n"
          "② 다음 각 호의 어느 하나에 해당하는 자에게는 3천만원 이하의 과태료를 부과한다.")
EXC_4_2 = ("특정금융정보법 제4조(불법재산 등으로 의심되는 거래의 보고 등)\n⑥ 금융회사등에 종사하는 자는 제1항에 따른 보고를 하려고 하거나 "
           "보고를 하였을 때에는 그 사실을 그 보고와 관련된 금융거래등의 상대방을 포함하여 다른 사람에게 누설하여서는 아니 된다. "
           "다만, 다음 각 호의 어느 하나에 해당하는 경우에는 그러하지 아니하다.\n"
           "2. 제3조제1항 각 호의 업무에 상당하는 업무를 수행하는 외국의 기관(이하 “외국금융정보분석기구”라 한다)에 대하여")
# 합성 조각(실제 법령 아님) — "알려서는 아니 된다" 형태의 끊김 확인용
EXC_SYN = "합성 규정 제1조(비밀 유지) 담당자는 보고 사실을 거래 상대방에게 알려서는 아니 된다."


def _chunk(cid, art, text):
    return LawChunk(cid, "특정금융정보법", "", "", art, "", 1, 1, text)


LAWS = {"FTRA_Act-제20조-1": _chunk("FTRA_Act-제20조-1", "제20조", EXC_20),
        "FTRA_Act-제4조-2": _chunk("FTRA_Act-제4조-2", "제4조", EXC_4_2),
        "FTRA_Rep-제99조-1": _chunk("FTRA_Rep-제99조-1", "제99조", EXC_SYN)}


def cite(doc, quote):
    r = Result()
    check_citations([{"doc_id": doc, "purpose": "법적 근거", "quote": quote}], r, DEFAULT_REGISTRY, LAWS)
    return r


# ============================================================================ A. 인용문
@pytest.mark.parametrize("doc,quote", [
    ("FTRA_Act-제20조-1", "3천만원 이하의 과태료를 부과한다"),
    ("FTRA_Act-제20조-1", "3천만원  이하의\n과태료를   부과한다"),                     # 공백 · 줄바꿈
    ("FTRA_Act-제20조-1", "명령·지시·검사에 따르지 아니하거나"),                       # U+00B7
    ("FTRA_Act-제20조-1", "명령・지시・검사에 따르지 아니하거나"),                     # U+30FB
    ("FTRA_Act-제20조-1", "명령ㆍ지시ㆍ검사에 따르지 아니하거나"),                     # 원문 U+318D
    ("FTRA_Act-제4조-2", '(이하 "외국금융정보분석기구"라 한다)'),                      # 곧은 따옴표
    ("FTRA_Act-제4조-2", "(이하 “외국금융정보분석기구”라 한다)"),                      # 원문 굽은 따옴표
    ("FTRA_Act-제4조-2", "다른 사람에게 누설하여서는 아니 된다"),
])
def test_quote_format_variants_pass(doc, quote):
    r = cite(doc, quote)
    assert r.issues == [], [i.to_dict() for i in r.issues]


@pytest.mark.parametrize("doc,quote,why", [
    ("FTRA_Act-제20조-1", "5천만원 이하의 과태료를 부과한다", "3천만원→5천만원"),
    ("FTRA_Act-제20조-1", "1천만원 이하의 과태료를 부과한다", "1억원→1천만원"),
    ("FTRA_Act-제20조-1", "3천만원 이하의 벌금을 부과한다", "과태료→벌금"),
    ("FTRA_Act-제4조-2", "다른 사람에게 누설할 수 있다", "금지→허용"),
    ("FTRA_Act-제4조-2", "다른 사람에게 누설하여서는 된다", "부정어 삭제"),
    ("FTRA_Act-제20조-1", "조치를 한 자", "'하지 아니한' 삭제"),
])
def test_quote_content_change_fails(doc, quote, why):
    r = cite(doc, quote)
    assert r.codes() == ["CITATION_QUOTE_MISMATCH"], why
    assert r.issues[0].found == quote and r.issues[0].expected      # 가장 비슷한 원문 구간을 기대값으로


@pytest.mark.parametrize("doc,quote", [
    ("FTRA_Act-제4조-2", "그 보고와 관련된 금융거래등의 상대방을 포함하여 다른 사람에게 누설하여서는"),
    ("FTRA_Act-제20조-1", "같은 항 각 호에 따른 조치를 하지"),
    ("FTRA_Act-제20조-1", "명령ㆍ지시ㆍ검사에 따르지"),
    ("FTRA_Rep-제99조-1", "담당자는 보고 사실을 거래 상대방에게 알려서"),
])
def test_quote_cut_before_negation(doc, quote):
    r = cite(doc, quote)
    assert r.codes() == ["CITATION_QUOTE_CUT_NEGATION"]
    i = r.issues[0]
    assert i.severity == "error" and ("아니" in i.expected)
    assert quote_in_chunk(quote, LAWS[doc])            # 연속 구간이긴 하다 — 그래서 따로 잡는다


def test_quote_cut_inside_number():
    r = cite("FTRA_Act-제20조-1", "천만원 이하의 과태료를 부과한다")   # 원문 "3천만원"
    assert r.codes() == ["CITATION_QUOTE_CUT_NUMBER"]
    assert match_quote("1억원 이하의 과태료", LAWS["FTRA_Act-제20조-1"]).cut_number is False


# ============================================================================ B. 사실 · 판단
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
            "missing_info": [], "additional_checks": [], "ai_recommendation": "recommend_investigation",
            "generator": {"mode": "mock"}}


def run(cf, **patch):
    op = base(cf)
    for k, v in patch.items():
        op[k] = op[k] + v if isinstance(op.get(k), list) else v
    return validate_opinion(op, cf)


def test_base_and_spec_format_pass(cases):
    for cf in cases.values():
        r = run(cf)
        assert r.ok and r.issues == [], [i.to_dict() for i in r.issues]


def test_hangul_particle_after_tx_id(cases):
    """'TX5001은' 처럼 조사가 붙어도 거래 ID 로 인식(전에는 \\b 경계 때문에 놓쳤음)."""
    c1 = cases["C1"]
    r = run(c1, facts=[{"text": "TX5001은 8,000달러를 보냈고 TX5002로도 보냈습니다.", "refs": ["tx:5001.amount_paid"]}])
    assert "UNKNOWN_TX_ID" in r.codes()
    assert next(i for i in r.issues if i.code == "UNKNOWN_TX_ID").found == "TX5002"


def test_tx_amount_swap(cases):
    r = run(cases["C1"], facts=[{"text": "TX4995는 2,250달러, TX4996은 2,400달러를 보냈습니다.",
                                 "refs": ["tx:4995.amount_paid", "tx:4996.amount_paid"]}])
    iss = [i for i in r.issues if i.code == "TX_AMOUNT_MISMATCH"]
    assert len(iss) == 2 and iss[0].expected == {"4995": [2400]} and iss[0].found == "2,250"


def test_tx_amount_respectively(cases):
    ok = run(cases["C1"], facts=[{"text": "TX4995와 TX4996은 각각 2,400달러와 2,250달러입니다.",
                                  "refs": ["tx:4995.amount_paid", "tx:4996.amount_paid"]}])
    bad = run(cases["C1"], facts=[{"text": "TX4995와 TX4996은 각각 2,250달러와 2,400달러입니다.",
                                   "refs": ["tx:4995.amount_paid", "tx:4996.amount_paid"]}])
    assert ok.ok and "TX_AMOUNT_MISMATCH" in bad.codes()


def test_computed_value(cases):
    r = run(cases["C1"], facts=[{"text": "직전 24시간 송금 합계는 4,800달러입니다.", "refs": ["agg:sender_out_24h_usd_sum"]}])
    i = next(i for i in r.issues if i.code == "COMPUTED_VALUE_MISMATCH")
    assert i.expected == {"agg:sender_out_24h_usd_sum": 4650} and i.found == "4,800"
    assert "UNBOUND_NUMBER" in r.codes()           # 기존 코드도 그대로 나옴
    r = run(cases["C1"], criteria=[{"id": 1, "text": "서로 다른 4곳으로 보냈습니다.", "refs": ["crit:1.n_receivers"]}])
    assert "COMPUTED_VALUE_MISMATCH" in r.codes()


def test_derived_sum_is_warning_only(cases):
    r = run(cases["C2"], facts=[{"text": "TX6980과 TX6990의 금액 합계는 7,800유로입니다.",
                                 "refs": ["tx:6980.amount_paid", "tx:6990.amount_paid"]}])
    assert r.ok and r.codes() == ["DERIVED_NUMBER"]


def test_future_reference_as_of(cases):
    r = run(cases["C1"], facts=[{"text": "같은 계좌는 2022-09-08 13:30에 다시 송금했습니다.", "refs": []}])
    i = next(i for i in r.issues if i.code == "FUTURE_REFERENCE")
    assert i.expected == "<= 2022-09-08 12:00" and i.found == "2022-09-08 13:30"
    assert "FUTURE_REFERENCE" in run(cases["C1"], facts=[{"text": "다음 날 같은 계좌가 돈을 보냈습니다.", "refs": []}]).codes()


def test_future_reference_without_as_of_uses_target_time(cases):
    c1 = copy.deepcopy(cases["C1"])
    c1.as_of = None
    r = run(c1, facts=[{"text": "TX5010은 1,900달러를 보냈습니다.", "refs": ["tx:5010.amount_paid"]}])
    i = next(i for i in r.issues if i.code == "FUTURE_REFERENCE")
    assert "대상 거래 시각 기준" in i.message and i.expected == "<= 2022-09-08 10:00"
    # as_of 가 있으면 as_of 이전 사후 거래는 사실 문장에 쓸 수 있다
    assert run(cases["C1"], facts=[{"text": "TX5010은 1,900달러를 보냈습니다.", "refs": ["tx:5010.amount_paid"]}]).ok


def test_after_target_tx_not_criterion_evidence(cases):
    r = run(cases["C1"], criteria=[{"id": 1, "text": "TX5010까지 포함하면 서로 다른 3곳으로 보냈습니다.",
                                    "refs": ["crit:1.n_receivers", "tx:5010.timestamp"]}])
    assert "AFTER_TARGET_AS_EVIDENCE" in r.codes()


def test_unsupported_judgment(cases):
    r = run(cases["C1"], inferences=[{"text": "자금세탁이 의심되는 흐름입니다.", "basis_refs": []}])
    assert r.blocked() == {"inferences[0]": ["UNSUPPORTED_JUDGMENT"]}
    op = base(cases["C1"])
    op.update(facts=[{"text": "검토가 필요한 거래입니다.", "refs": []}], citations=[],
              ai_recommendation="recommend_priority_review")
    r = validate_opinion(op, cases["C1"])
    assert "UNSUPPORTED_JUDGMENT" in r.blocked()["ai_recommendation"]


def test_role_confusion(cases):
    r = run(cases["C1"], inferences=[{"text": "담당자가 이 거래를 우선 보고 대상으로 결정했습니다.", "basis_refs": ["crit:1.n_receivers"]}])
    assert "ROLE_CONFUSION" in r.codes()
    for v in ("exclude", "priority_report", "우선 보고 검토"):
        assert "ROLE_CONFUSION" in run(cases["C1"], ai_recommendation=v).codes()
    # "담당자가 최종 판단합니다" 는 역할을 바르게 쓴 문장
    assert run(cases["C1"], facts=[{"text": "담당자가 최종 판단할 수 있도록 근거를 정리했습니다.", "refs": []}]).ok


def test_must_abstain(cases):
    c3 = cases["C3"]
    r = run(c3, ai_recommendation="recommend_priority_review")
    i = next(i for i in r.issues if i.code == "MUST_ABSTAIN")
    assert "판단 불가" in i.message and i.expected == ["recommend_investigation"]
    assert run(c3).ok
    assert "MUST_ABSTAIN" in run(c3, inferences=[{"text": "명백히 의심스러운 거래로 우선 검토가 필요합니다.",
                                                  "basis_refs": ["crit:4.n_prior_sends"]}]).codes()
    assert "CRITERION_UNDETERMINED" in run(c3, criteria=[{"id": 4, "text": "금액이 크게 늘었습니다.",
                                                          "refs": ["crit:4.n_prior_sends"]}]).codes()
    # 해당 기준이 있는 사례(C1)에서는 우선 검토 권고 가능
    assert run(cases["C1"], ai_recommendation="recommend_priority_review").ok


def test_relation_mismatch(cases):
    r = run(cases["C1"], facts=[{"text": "TX5001은 902:B0002 계좌에서 901:A0001 계좌로 보낸 거래입니다.",
                                 "refs": ["tx:5001.sender", "tx:5001.receiver"]}])
    assert r.codes().count("RELATION_MISMATCH") == 2
    assert r.issues[0].expected == "901:A0001 → 902:B0002"


def test_article_numbers_and_foreign_purpose(cases):
    r = run(cases["C1"], facts=[{"text": "특금법 시행령 제7조 제1항에 따라 TX5001의 8,000달러를 적습니다.",
                                 "refs": ["tx:5001.amount_paid"]}])
    assert r.ok, [i.to_dict() for i in r.issues]
    r = Result()
    check_citations([{"doc_id": "FFIEC_APPX_F", "purpose": "법적 근거"}], r, DEFAULT_REGISTRY)
    assert r.codes() == ["FOREIGN_AS_LEGAL_BASIS"]


def test_checks_can_mention_case_tx_without_refs(cases):
    r = run(cases["C1"], additional_checks=["TX5010 이후 906:E0005 계좌의 거래를 확인하세요."],
            missing_info=["④ 금액 급증은 이전 송금이 2건뿐이라 판단할 수 없습니다."])
    assert r.ok, [i.to_dict() for i in r.issues]
    assert "UNKNOWN_TX_ID" in run(cases["C1"], additional_checks=["TX5100의 수취 계좌를 확인하세요."]).codes()


# ============================================================================ B-2. 근거 지지(12/9)
@pytest.mark.parametrize("case,text,refs,bad", [
    ("C2", "TX7002는 3,500달러를 보낸 거래입니다.", ["tx:7002.amount_paid"], True),        # 통화(유로)
    ("C2", "TX7002는 3,500유로를 보낸 거래입니다.", ["tx:7002.amount_paid"], False),
    ("C1", "TX4996은 수표로 보낸 거래입니다.", ["tx:4996.payment_format"], True),           # 결제 방식(ACH)
    ("C1", "TX4996은 ACH로 보낸 거래입니다.", ["tx:4996.payment_format"], False),
    ("C1", "TX4995는 905번 은행 계좌로 보낸 거래입니다.", ["tx:4995.receiver"], True),      # 은행(904)
    ("C1", "TX4995는 904번 은행 계좌로 보낸 거래입니다.", ["tx:4995.receiver"], False),
])
def test_attr_mismatch(cases, case, text, refs, bad):
    r = run(cases[case], facts=[{"text": text, "refs": refs}])
    assert ("ATTR_MISMATCH" in r.codes()) is bad and r.ok is (not bad), [i.to_dict() for i in r.issues]


def test_account_and_time_of_other_tx(cases):
    c1 = cases["C1"]
    assert "RELATION_MISMATCH" in run(c1, facts=[{"text": "TX4996의 수취 계좌는 904:C0003입니다.",
                                                  "refs": ["tx:4996.receiver"]}]).codes()
    assert "RELATION_MISMATCH" in run(c1, facts=[{"text": "TX4995는 903:Z0009 계좌가 받은 돈입니다.",
                                                  "refs": ["tx:4995.receiver"]}]).codes()
    assert "DATETIME_MISMATCH" in run(c1, facts=[{"text": "TX4996은 08:10에 보낸 거래입니다.",
                                                  "refs": ["tx:4996.receiver"]}]).codes()
    assert run(c1, facts=[{"text": "TX4996은 09:05에 905:D0004 계좌로 보낸 거래입니다.", "refs": ["tx:4996.receiver"]}]).ok


def test_weak_support(cases):
    c1, c2 = cases["C1"], cases["C2"]
    weak = run(c1, inferences=[{"text": "같은 계좌가 수차례 돈을 내보냈습니다.", "basis_refs": ["tx:4996.amount_paid"]}])
    assert weak.blocked() == {"inferences[0]": ["WEAK_SUPPORT"]}
    assert run(c1, inferences=[{"text": "같은 계좌가 여러 곳으로 돈을 내보냈습니다.", "basis_refs": ["crit:1.n_receivers"]}]).ok
    assert run(c1, inferences=[{"text": "TX4995, TX4996으로 여러 차례 보냈습니다.",
                                "basis_refs": ["tx:4995.amount_paid", "tx:4996.amount_paid"]}]).ok
    assert "WEAK_SUPPORT" in run(c2, facts=[{"text": "이번 송금은 평소보다 금액이 급증했습니다.",
                                             "refs": ["crit:4.multiple"]}]).codes()     # 기준선은 있으나 ④ 해당 아님
    assert run(c2, facts=[{"text": "이번 송금은 평소 송금액의 1.2배입니다.", "refs": ["crit:4.multiple"]}]).ok


def test_after_target_tx_not_inference_evidence(cases):
    r = run(cases["C1"], inferences=[{"text": "TX5010까지 보면 분산 송금으로 보입니다.",
                                      "basis_refs": ["crit:1.n_receivers", "tx:5010.receiver"]}])
    assert "AFTER_TARGET_AS_EVIDENCE" in r.codes()
    assert "FUTURE_REFERENCE" in run(cases["C1"], facts=[{"text": "같은 계좌는 13:10에 다시 보냈습니다.", "refs": []}]).codes()
    assert "FUTURE_REFERENCE" in run(cases["C3"], facts=[{"text": "대상 거래 5시간 뒤 다시 보냈습니다.", "refs": []}]).codes()


@pytest.mark.parametrize("doc,quote,purpose,bad", [
    ("FTRA_Act-제20조-1", "3천만원 이하의 과태료를 부과한다", "미보고 시 5천만원 이하 과태료", True),
    ("FTRA_Act-제20조-1", "3천만원 이하의 과태료를 부과한다", "미보고 시 3천만원 이상 과태료", True),
    ("FTRA_Act-제20조-1", "3천만원 이하의 과태료를 부과한다", "미보고 시 3천만원 이하 과태료", False),
    ("FTRA_Act-제4조-2", "다른 사람에게 누설하여서는 아니 된다", "보고 사실은 상대방에게 알릴 수 있음", True),
    ("FTRA_Act-제4조-2", "다른 사람에게 누설하여서는 아니 된다", "보고 사실 누설 금지", False),
])
def test_citation_misread(doc, quote, purpose, bad):
    r = Result()
    check_citations([{"doc_id": doc, "purpose": purpose, "quote": quote}], r, DEFAULT_REGISTRY, LAWS)
    assert ("CITATION_MISREAD" in r.codes()) is bad, [i.to_dict() for i in r.issues]


# ============================================================================ C. 추적 정보
def test_result_serializable_and_blocked(cases):
    r = run(cases["C1"], facts=[{"text": "TX5001은 2,400달러를 보낸 거래입니다.", "refs": ["tx:5001.amount_paid"]}],
            additional_checks=["B 계좌를 확인하세요."])
    d = json.loads(json.dumps(r.to_dict(), ensure_ascii=False))
    assert d["ok"] is False
    i = next(x for x in d["issues"] if x["code"] == "TX_AMOUNT_MISMATCH")
    assert {"code", "where", "field", "index", "message", "severity", "expected", "found"} <= set(i)
    assert i["where"] == "facts[1]" and i["field"] == "facts" and i["index"] == 1
    assert d["blocked"] == {"facts[1]": ["TX_AMOUNT_MISMATCH", "MISBOUND_NUMBER"]}


def test_annotate_opinion(cases):
    c1 = cases["C1"]
    op = base(c1)
    op["facts"].append({"text": "TX5001은 2,400달러를 보낸 거래입니다.", "refs": ["tx:5001.amount_paid"]})
    op["citations"] = []
    rows = {x["where"]: x for x in annotate_opinion(op, validate_opinion(op, c1))}
    assert rows["facts[0]"]["status"] == "ok"
    assert rows["facts[1]"]["status"] == "blocked" and rows["facts[1]"]["codes"] == ["TX_AMOUNT_MISMATCH", "MISBOUND_NUMBER"]
    assert rows["facts[1]"]["issues"][0]["expected"] == {"5001": [8000]}


def test_legacy_opinion_format_still_supported(cases):
    op = base(cases["C1"])
    del op["ai_recommendation"], op["inferences"], op["missing_info"], op["generator"]
    op["opinion"] = "추가 검토 권고"
    assert validate_opinion(op, cases["C1"]).ok
    op["opinion"] = "제외"
    assert {"OPINION_LABEL", "ROLE_CONFUSION"} <= set(validate_opinion(op, cases["C1"]).codes())


# ============================================================================ D. 평가 세트
def test_eval_set_runs():
    import eval_validator as ev
    out = ev.run(FIX / "cases.json", None)
    s = ev.summarize(out["rows"])
    n_wrong = sum(b["n"] for b in s["by"].values())
    hit = sum(b["hit"] for b in s["by"].values())
    assert s["n_ok"] >= 40 and n_wrong >= 40
    assert hit / n_wrong >= 0.95                       # 회귀 방지 — 실제 수치는 docs/validator_eval.md
    assert len(s["false_block"]) / s["n_ok"] <= 0.10
    assert sum(b["blocked"] for b in s["by"].values()) == n_wrong   # 틀린 문장은 모두 error 로 차단(코드 무관)
