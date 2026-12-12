"""070 고정 빌드 — 담당자 화면 · CaseFacts · 관련 거래 · RAG 입력에 070 이 관여하지 않은 정보가 섞이는지 (초안).

붙이는 곳: WhiteEye-DL_BE/tests/test_view_bank_scope.py (BE main c6f2c2e 에서 시험). FastAPI · Kafka 없이 돈다.

A. 새는 경로 재현 — 지금 코드에 전체 시야 입력을 넣으면 실제로 새는 것을 보인다(지금 통과).
B. 지켜야 할 조건 — 070 으로 거른 입력이면 0건. 지금은 serve_070() 이 테스트 안에서 거른다.
   BE 에 은행 빌드가 생기면 serve_070() 한 곳만 그 함수 호출로 바꾸면 된다.
C. 아직 안 된 것 — xfail(strict). 고치면 XPASS 로 실패하므로 표시를 지우면 된다.
"""
import json

import pandas as pd
import pytest

from whiteeye_be.build import build
from whiteeye_be.case_facts import CaseFactsIndex
from whiteeye_be.config import Settings
from whiteeye_be.contracts import load_serving
from whiteeye_be.prepare_model_sample import prepare_model_sample
from whiteeye_be.related import RelatedIndex
from whiteeye_be.review_assist import AssistStore, StoredGenerator, TemplateGenerator, assist, template_opinion

VIEW, DAY, TX = "070", "2022-09-07", "100"
AS_OF = pd.Timestamp("2022-09-07 23:59:59")
S = Settings(k=20)

# tx, 시각, 보낸 은행(원본 문자열), 보낸 계좌(정수 은행:계좌), 받은 은행, 받은 계좌, USD
ROWS = [
    ("1", "09-05 10:00", "070", "70:A", "011", "11:P", 100), ("2", "09-05 11:00", "070", "70:A", "011", "11:Q", 100),
    ("3", "09-06 09:00", "070", "70:A", "011", "11:R", 100),
    (TX, "09-07 13:05", "070", "70:A", "011", "11:B", 1000),                   # 기준 거래
    ("101", "09-07 15:00", "070", "70:A", "011", "11:B", 10),                  # 070 의 다른 거래
    ("400", "09-07 12:00", "012", "12:X", "070", "70:A", 50),                  # 070 이 받은 거래(보임)
    # ---- 아래는 070 이 관여하지 않은 거래 ----
    ("401", "09-07 11:00", "016", "16:V", "012", "12:X", 900),                 # ③ 연쇄 2단계
    ("402", "09-07 10:00", "017", "17:W", "016", "16:V", 900),                 # ③ 연쇄 3단계
    ("200", "09-07 08:00", "012", "12:M", "011", "11:B", 700),                 # ⑤ 받는 계좌로 모임
    ("201", "09-07 08:10", "013", "13:N", "011", "11:B", 700),
    ("202", "09-07 08:20", "014", "14:O", "011", "11:B", 700),
    ("300", "09-07 14:00", "011", "11:B", "015", "15:Z", 5000),                # 받은 계좌가 다시 보냄
]
VISIBLE = {r[0] for r in ROWS if VIEW in (r[2], r[4])}
OUTSIDE = {r[0] for r in ROWS} - VISIBLE


def raw_all() -> pd.DataFrame:
    return pd.DataFrame([{
        "tx_id": t, "timestamp": pd.Timestamp("2022-" + ts), "from_bank": fb, "to_bank": tb, "sender": s, "receiver": r,
        "amount_paid": float(a), "payment_currency": "US Dollar", "amount_received": float(a),
        "receiving_currency": "US Dollar", "payment_format": "Cheque", "amount_usd": float(a),
    } for t, ts, fb, s, tb, r, a in ROWS])


def scores_for(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw[raw["timestamp"] >= DAY].sort_values("tx_id", key=lambda c: c.astype(int))
    return pd.DataFrame({"tx_id": d["tx_id"], "day": DAY, "score": range(len(d), 0, -1),
                         "rank_in_day": range(1, len(d) + 1), "model_run_id": "m"}).astype({"score": float})


NO_RULES = pd.DataFrame({c: pd.Series(dtype=str) for c in ("tx_id", "rule_id", "reason_text")})


def serve(raw, out, scores=None, rules=NO_RULES):
    build(raw, scores_for(raw) if scores is None else scores, rules, S, out)
    return load_serving(out)


def serve_070(out, scores=None, rules=NO_RULES):
    """BE 은행 빌드 자리. 원본 문자열(DATA §9-6)로 먼저 거르고, 그 뒤 색인 · 기준 · 관련 거래를 만든다."""
    raw = raw_all()
    return serve(raw[(raw["from_bank"] == VIEW) | (raw["to_bank"] == VIEW)].reset_index(drop=True), out, scores, rules)


def facts_of(sv, tx=TX):
    return CaseFactsIndex(sv.txns, sv.scores, S).build(tx, AS_OF)


def tx_ids(facts) -> set[str]:
    return ({facts["target"]["tx_id"]} | {r["tx"]["tx_id"] for r in facts["related"]}
            | {t for c in facts["criteria"] for t in c["evidence_tx_ids"]})


def met(facts) -> dict:
    return {c["id"]: c["met"] for c in facts["criteria"]}


@pytest.fixture
def full(tmp_path):
    return serve(raw_all(), tmp_path / "full")


@pytest.fixture
def bank(tmp_path):
    return serve_070(tmp_path / "bank")


# ---------------------------------------------------------------- A. 새는 경로 재현
def test_A1_full_input_leaks_into_case_facts_and_related(full):
    f = facts_of(full)
    assert {"200", "201", "202", "300", "401", "402"} <= tx_ids(f)       # 관련 거래 + ③ · ⑤ 근거
    assert met(f)[3] is True and met(f)[5] is True
    assert f["aggregates"]["receiver_in_24h_count"] == 3                 # 타행 입금만 센 값
    assert {"300", "200"} <= {i.tx_id for i in RelatedIndex(full.txns).related(TX, AS_OF, S).items}


def test_A2_subsetting_only_scores_still_leaks(tmp_path):
    """점수 파일만 070 으로 자르고 거래(raw)를 그대로 두면, 목록은 070 인데 근거는 전체 시야다."""
    raw = raw_all()
    sv = serve(raw, tmp_path / "o", scores=scores_for(raw[raw["tx_id"].isin(VISIBLE)]))
    assert set(sv.scores["tx_id"]) <= VISIBLE
    assert set(";".join(sv.close_queue["related_tx_ids"]).split(";")) & OUTSIDE
    assert tx_ids(facts_of(sv)) & OUTSIDE


def test_A3_rule_text_from_full_view_passes_the_build(tmp_path):
    """모의 규칙은 BE 밖에서 계산돼 온다. 전체 시야로 센 규칙이면 거래를 걸러도 사유 문구로 C 정보가 남는다."""
    rules = pd.DataFrame({"tx_id": [TX], "rule_id": ["R-03"], "reason_text": ["24시간 안에 여러 번 받은 계좌"]})
    sv = serve_070(tmp_path / "o", rules=rules)
    assert facts_of(sv)["aggregates"]["receiver_in_24h_count"] == 0      # 070 에서는 입금이 한 건도 안 보임
    assert sv.rule_hits["rule_id"].tolist() == ["R-03"]                  # 그래도 경보는 남음


def test_A4_old_full_view_assist_is_served_after_switch(full, bank, tmp_path):
    """심사 의견 DB 는 tx_id 로만 찾는다. 전체 시야 때 만든 의견이 070 빌드로 바꾼 뒤에도 나온다."""
    db = tmp_path / "reviews.sqlite"
    AssistStore(db).add(TX, assist(facts_of(full), TemplateGenerator()))
    text = json.dumps(AssistStore(db).latest(TX)["ai_assist"], ensure_ascii=False)
    assert "연쇄 이동" in text and met(facts_of(bank))[3] is not True


# ---------------------------------------------------------------- B. 지켜야 할 조건
def test_B1_no_outside_transaction_anywhere(bank):
    assert set(bank.txns["tx_id"]) == VISIBLE
    assert set(";".join(bank.close_queue["related_tx_ids"]).split(";")) - {""} <= VISIBLE
    assert bank.minutes["n_transactions"].sum() == len(VISIBLE)
    for tx in bank.scores["tx_id"]:
        assert tx_ids(facts_of(bank, tx)) <= VISIBLE


def test_B2_rag_input_and_template_text_have_no_outside_account(bank):
    outside = {a for r in ROWS if r[0] in OUTSIDE for a in (r[3], r[5])} - {a for r in ROWS if r[0] in VISIBLE for a in (r[3], r[5])}
    f = facts_of(bank)
    body = json.dumps([f, template_opinion(f)], ensure_ascii=False)
    assert outside and not [a for a in outside if a in body]


def test_B3_filter_must_use_original_bank_string():
    """계좌 앞자리는 정수라 012 와 0012 가 섞인다. 070 은 우연히 같은 결과지만 규칙은 원본 문자열이다."""
    raw = pd.DataFrame({"from_bank": ["012", "0012"], "sender": ["12:A", "12:B"]})
    assert raw["sender"].str.startswith("12:").sum() == 2 and (raw["from_bank"] == "012").sum() == 1
    assert not raw_all()["sender"].str.startswith(VIEW + ":").any()      # "070:" 로 찾으면 0건


def test_B4_history_before_the_first_score_day_is_kept(bank):
    """점수는 9/7~8 만, 거래는 9/1 부터. 하루치만 넣으면 ④ 가 이력 부족으로 null 이 된다."""
    assert met(facts_of(bank))[4] is True
    assert facts_of(bank)["criteria"][3]["values"]["n_prior_sends"] == 3


# ---------------------------------------------------------------- C. 아직 안 된 것
@pytest.mark.xfail(strict=True, reason="criteria.py:200 은 true/false 만 냄 — D-F6 판단 불가(null) 미구현")
def test_C1_fan_in_at_external_receiver_is_undetermined(bank):
    assert met(facts_of(bank))[5] is None


@pytest.mark.xfail(strict=True, reason="criteria.py:194 — 12:X 앞 구간이 안 보이는데 false")
def test_C2_chain_cut_at_external_account_is_undetermined(bank):
    assert met(facts_of(bank))[3] is None


@pytest.mark.xfail(strict=True, reason="case_facts.py:141-152 에 관측 범위 문장 없음")
def test_C3_unknowns_say_other_banks_are_not_visible(bank):
    assert any("다른 은행" in u or "타행" in u for u in facts_of(bank)["unknowns"])


@pytest.mark.xfail(strict=True, reason="review_assist.py:97 이 숫자가 든 unknowns 를 뺌 — '070' · '③' 도 숫자로 봄")
def test_C4_view_limit_sentence_survives_in_template(bank):
    f = facts_of(bank)
    f["unknowns"].append("③ 연쇄 이동: 070 은행에서 상대 계좌의 앞 거래를 확인할 수 없음")
    assert any("070" in u for u in template_opinion(f)["missing_info"])


@pytest.mark.xfail(strict=True, reason="review_assist.py:50 — 070 에서 보이는 건수를 전체 입금 건수처럼 씀")
def test_C5_receiver_count_sentence_states_the_scope(bank):
    [s] = [x["text"] for x in template_opinion(facts_of(bank))["facts"] if x["text"].startswith("받는 계좌는")]
    assert "은행" in s


@pytest.mark.xfail(strict=True, reason="build.py:79 — 전체 순위를 그대로 받으면 조용히 빈 목록이 됨")
def test_C6_global_rank_is_rejected(tmp_path):
    sc = scores_for(raw_all()[lambda d: d["tx_id"].isin(VISIBLE)]).assign(rank_in_day=lambda d: d["rank_in_day"] + 2950)
    try:
        sv = serve_070(tmp_path / "o", scores=sc)
    except ValueError:
        return                                                          # 거부하면 좋음
    assert len(sv.close_queue), "순위가 1부터가 아닌 점수인데 오류 없이 빈 목록"


@pytest.mark.xfail(strict=True, reason="prepare_model_sample.py:77-85 가 scenario · status · view_bank 를 버림")
def test_C7_model_card_keeps_reference_label(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    pd.DataFrame({"tx_id": [10], "event_time": [f"{DAY} 09:10:00"], "from_bank_id": [70], "from_account": ["A"],
                  "to_bank_id": [11], "to_account": ["B"], "amount_paid": [1.0], "payment_currency": ["US Dollar"],
                  "amount_received": [1.0], "receiving_currency": ["US Dollar"], "payment_format": ["Cash"],
                  "amount_usd_est": [1.0]}).to_parquet(src / "transactions.parquet")
    pd.DataFrame({"tx_id": [10], "day": [DAY], "model_run_id": ["m"], "score_raw": [0.1],
                  "rank_in_day": [1]}).to_parquet(src / "scores.parquet")
    NO_RULES.to_parquet(src / "rule_hits.parquet")
    (src / "model_card.json").write_text(json.dumps({
        "model_run_id": "m", "model_name": "lgbm", "data_version": "v", "scenario": "C-ref", "status": "reference",
        "view_bank": VIEW}), "utf-8")
    prepare_model_sample(src, tmp_path / "in")
    card = json.loads((tmp_path / "in" / "model_card_m.json").read_text("utf-8"))
    assert (card.get("scenario"), card.get("status"), card.get("view_bank")) == ("C-ref", "reference", VIEW)


@pytest.mark.xfail(strict=True, reason="stored 의견은 case_id 로만 찾음 — 어느 시야의 CaseFacts 로 만들었는지 확인 안 함")
def test_C8_full_view_stored_opinion_is_not_shown(full, bank, tmp_path):
    """전체 시야 CaseFacts 로 만든 저장본. 숫자 · 거래 ID 문장은 검증기가 막지만 숫자 없는 문장은 통과한다."""
    op = template_opinion(facts_of(full))
    leak = "받는 계좌가 받은 돈을 다른 은행 계좌로 다시 보낸 흐름을 확인하세요."
    op["additional_checks"] = [leak]
    f = facts_of(bank)
    (tmp_path / f"{f['case_id']}.json").write_text(json.dumps(op, ensure_ascii=False), "utf-8")
    out = assist(f, StoredGenerator(tmp_path))
    assert leak not in json.dumps(out["ai_assist"], ensure_ascii=False)
