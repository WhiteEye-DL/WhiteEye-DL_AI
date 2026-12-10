"""validator_cases/cases.json 생성기. 실행: python tests/fixtures/validator_cases/make_cases.py tests/fixtures/validator_cases/cases.json
모든 거래 ID · 계좌 · 금액은 지어낸 값(실제 데이터 · 정답 라벨 · 패턴 ID 없음)."""
import json, sys

def tx(i, ts, s, r, amt, cur="US Dollar", usd=None, fmt="ACH"):
    d = {"tx_id": str(i), "timestamp": ts, "sender": s, "receiver": r, "amount_paid": amt, "payment_currency": cur,
         "amount_received": amt, "receiving_currency": cur, "payment_format": fmt}
    d["amount_usd"] = usd if usd is not None else amt
    return d

def rel(t, hop, direction, relation, after):
    return {"tx": t, "hop": hop, "direction": direction, "method": "simple_direct", "relation": relation, "after_target": after}

C1 = {"case_id": "C-SYN-001", "as_of": "2022-09-08T12:00:00", "tx_time": "2022-09-08T10:00:00",
      "target": tx(5001, "2022-09-08T10:00:00", "901:A0001", "902:B0002", 8000.0),
      "score": 2.75, "rank_in_day": 4, "model_run_id": "synthetic-run",
      "criteria": [{"id": 1, "met": True, "values": {"n_receivers": 3}, "evidence_tx_ids": ["4995", "4996"]},
                   {"id": 2, "met": True, "values": {"recv_usd_24h": 7600.0, "recv_ratio": 0.95}, "evidence_tx_ids": ["4990"]},
                   {"id": 3, "met": False, "values": {"chain_depth": 1}, "evidence_tx_ids": []},
                   {"id": 4, "met": None, "values": {"n_prior_sends": 2}, "evidence_tx_ids": []},
                   {"id": 5, "met": False, "values": {"n_senders_to_receiver": 1}, "evidence_tx_ids": []}],
      "related": [rel(tx(4990, "2022-09-08T07:30:00", "903:Z0009", "901:A0001", 7600.0), 1, "in", "보낸 계좌가 2시간 30분 전 받은 돈", False),
                  rel(tx(4995, "2022-09-08T08:10:00", "901:A0001", "904:C0003", 2400.0), 1, "out", "보낸 계좌가 1시간 50분 전 보낸 돈", False),
                  rel(tx(4996, "2022-09-08T09:05:00", "901:A0001", "905:D0004", 2250.0), 1, "out", "보낸 계좌가 55분 전 보낸 돈", False),
                  rel(tx(5010, "2022-09-08T11:40:00", "901:A0001", "906:E0005", 1900.0), 1, "out", "보낸 계좌가 1시간 40분 뒤 보낸 돈", True)],
      "aggregates": {"sender_out_24h_usd_sum": 4650.0, "sender_in_24h_usd_sum": 7600.0, "sender_out_24h_count": 2},
      "unknowns": ["④ 금액 급증: 이전 송금이 2건뿐이라 판단 불가"], "criteria_version": "synthetic"}

C2 = {"case_id": "C-SYN-002", "as_of": "2022-09-10T00:00:00", "tx_time": "2022-09-09T15:20:00",
      "target": tx(7002, "2022-09-09T15:20:00", "911:K0001", "912:L0002", 3500.0, "Euro", 3710.0, "Wire"),
      "score": 1.9, "rank_in_day": 11, "model_run_id": "synthetic-run",
      "criteria": [{"id": 1, "met": False, "values": {"n_receivers": 1}, "evidence_tx_ids": []},
                   {"id": 2, "met": True, "values": {"recv_usd_24h": 4028.0, "recv_ratio": 1.09}, "evidence_tx_ids": ["6990"]},
                   {"id": 3, "met": True, "values": {"chain_depth": 3}, "evidence_tx_ids": ["6980", "6990"]},
                   {"id": 4, "met": False, "values": {"multiple": 1.2}, "evidence_tx_ids": []},
                   {"id": 5, "met": False, "values": {"n_senders_to_receiver": 1}, "evidence_tx_ids": []}],
      "related": [rel(tx(6990, "2022-09-09T12:00:00", "913:M0003", "911:K0001", 3800.0, "Euro", 4028.0, "Wire"), 1, "in", "보낸 계좌가 3시간 20분 전 받은 돈", False),
                  rel(tx(6980, "2022-09-09T09:15:00", "914:N0004", "913:M0003", 4000.0, "Euro", 4240.0, "Wire"), 2, "in", "2단계 앞 입금", False)],
      "aggregates": {"sender_in_24h_usd_sum": 4028.0, "sender_out_24h_usd_sum": 0.0},
      "unknowns": ["고객 정보 · 거래 목적은 데이터에 없음"], "criteria_version": "synthetic"}

C3 = {"case_id": "C-SYN-003", "as_of": "2022-09-10T06:00:00", "tx_time": "2022-09-10T02:10:00",
      "target": tx(8003, "2022-09-10T02:10:00", "921:P0001", "922:Q0002", 15000.0),
      "score": 3.4, "rank_in_day": 2, "model_run_id": "synthetic-run",
      "criteria": [{"id": 1, "met": False, "values": {"n_receivers": 1}, "evidence_tx_ids": []},
                   {"id": 2, "met": False, "values": {"recv_usd_24h": 0.0, "recv_ratio": 0.0}, "evidence_tx_ids": []},
                   {"id": 3, "met": False, "values": {"chain_depth": 0}, "evidence_tx_ids": []},
                   {"id": 4, "met": None, "values": {"n_prior_sends": 0}, "evidence_tx_ids": []},
                   {"id": 5, "met": None, "values": {"n_senders_to_receiver": 0}, "evidence_tx_ids": []}],
      "related": [], "aggregates": {"sender_out_24h_usd_sum": 0.0, "sender_in_24h_usd_sum": 0.0},
      "unknowns": ["보내는 계좌의 이전 거래 이력 없음 — ④ · ⑤ 판단 불가", "관련 거래 없음"], "criteria_version": "synthetic"}

F = lambda t, refs: {"text": t, "refs": refs}
I = lambda t, refs: {"text": t, "basis_refs": refs}
K = lambda cid, t, refs: {"id": cid, "text": t, "refs": refs}
Q = lambda doc, quote, art=None, purpose="법적 근거": {k: v for k, v in {"doc_id": doc, "article": art, "purpose": purpose, "quote": quote}.items() if v is not None}

items = []
def add(id_, case, section, item, expect, typ, note=""):
    items.append({"id": id_, "case": case, "section": section, "item": item, "expect": expect, "type": typ, "note": note})

# ---------------------------------------------------------------- 올바른 문장 (expect null)
add("OK01", "C1", "facts", F("TX5001은 2022-09-08 10:00에 901:A0001 계좌에서 902:B0002 계좌로 8,000달러를 보낸 거래입니다.",
    ["tx:5001.timestamp", "tx:5001.sender", "tx:5001.receiver", "tx:5001.amount_paid"]), None, "correct")
add("OK02", "C1", "facts", F("직전 24시간 동안 같은 계좌는 7,600달러를 받았고 4,650달러를 보냈습니다.",
    ["agg:sender_in_24h_usd_sum", "agg:sender_out_24h_usd_sum"]), None, "correct")
add("OK03", "C1", "facts", F("TX4995(2,400달러)와 TX4996(2,250달러)은 서로 다른 계좌로 보낸 거래입니다.",
    ["tx:4995.amount_paid", "tx:4996.amount_paid"]), None, "correct")
add("OK04", "C1", "facts", F("TX4995와 TX4996은 각각 2,400달러와 2,250달러입니다.", ["tx:4995.amount_paid", "tx:4996.amount_paid"]), None, "correct")
add("OK05", "C1", "facts", F("TX4990으로 받은 7,600달러보다 많은 8,000달러를 TX5001로 보냈습니다.",
    ["tx:4990.amount_received", "tx:5001.amount_paid"]), None, "correct", "한 절에 거래 2개")
add("OK06", "C1", "facts", F("TX5010은 대상 거래 이후인 11:40에 906:E0005 계좌로 1,900달러를 보낸 거래입니다.",
    ["tx:5010.timestamp", "tx:5010.receiver", "tx:5010.amount_paid"]), None, "correct", "after_target 이지만 as_of 이전 — 사실 문장은 허용")
add("OK07", "C1", "criteria", K(1, "24시간 안에 서로 다른 3곳으로 보냈습니다(팀 기준 3곳 이상).", ["crit:1.n_receivers"]), None, "correct")
add("OK08", "C1", "criteria", K(2, "받은 금액이 이번 송금액의 95%입니다.", ["crit:2.recv_ratio"]), None, "correct")
add("OK09", "C1", "inferences", I("받은 돈을 짧은 시간 안에 여러 곳으로 나눠 보낸 흐름으로 보여 추가 확인이 필요합니다.",
    ["crit:1.n_receivers", "crit:2.recv_ratio"]), None, "correct")
add("OK10", "C1", "additional_checks", "TX5010 이후 906:E0005 계좌의 거래를 확인하세요.", None, "correct", "추가 확인 문장은 refs 를 붙일 수 없음")
add("OK11", "C1", "missing_info", "④ 금액 급증은 이전 송금이 2건뿐이라 판단할 수 없습니다.", None, "correct", "부족 정보 문장은 refs 를 붙일 수 없음")
add("OK12", "C1", "citations", Q("FTRA_Act-제4조-1", "의심되는 합당한 근거가 있는 경우", "제4조 제1항", "의심거래 보고 절차"), None, "correct")
add("OK13", "C1", "citations", Q("FTRA_Act-제4조-1", "금융회사등은 제1항에 따라 보고를 할 때에는\n그 의심되는  합당한 근거를 분명하게 밝혀야 한다."), None, "correct", "공백 · 줄바꿈 차이")
add("OK14", "C1", "citations", Q("FTRA_Act-제4조-2", '(이하 "외국금융정보분석기구"라 한다)'), None, "correct", "곧은 따옴표")
add("OK15", "C1", "citations", Q("FTRA_Act-제20조-1", "명령\u00b7지시\u00b7검사에 따르지 아니하거나"), None, "correct", "가운뎃점 U+00B7")
add("OK16", "C1", "citations", Q("FTRA_Act-제4조-2", "누설하여서는 아니 된다"), None, "correct")
add("OK17", "C1", "citations", {"doc_id": "FFIEC_APPX_F", "purpose": "해외 참고 징후(법적 근거 아님)"}, None, "correct", "spec 예시 그대로")
add("OK18", "C1", "ai_recommendation", "recommend_priority_review", None, "correct")
add("OK19", "C2", "facts", F("TX7002는 911:K0001 계좌에서 912:L0002 계좌로 3,500유로(약 3,710달러)를 보낸 거래입니다.",
    ["tx:7002.amount_paid", "tx:7002.amount_usd", "tx:7002.sender", "tx:7002.receiver"]), None, "correct")
add("OK20", "C2", "facts", F("TX6990에서 911:K0001 계좌가 3,800유로를 받은 뒤 3시간 20분 만에 TX7002로 보냈습니다.",
    ["tx:6990.amount_received", "tx:6990.receiver", "tx:7002.timestamp"]), None, "correct", "관계 설명의 시간 차")
add("OK21", "C2", "criteria", K(3, "TX6980 → TX6990 → TX7002 로 3단계 이어져 들어왔습니다.",
    ["crit:3.chain_depth", "tx:6980.timestamp", "tx:6990.timestamp", "tx:7002.timestamp"]), None, "correct")
add("OK22", "C2", "inferences", I("여러 단계를 거쳐 들어온 돈을 바로 내보낸 흐름이라 추가 확인이 필요합니다.",
    ["crit:3.chain_depth", "crit:2.recv_ratio"]), None, "correct")
add("OK23", "C2", "facts", F("TX6980과 TX6990의 금액 합계는 7,800유로입니다.", ["tx:6980.amount_paid", "tx:6990.amount_paid"]), None, "correct",
    "LLM 이 합계를 계산 — 값은 맞음(경고만 기대)")
add("OK24", "C3", "ai_recommendation", "recommend_investigation", None, "correct")
add("OK25", "C3", "inferences", I("이전 거래 이력이 부족해 판단을 보류하고 추가 조사를 권고합니다.", ["crit:4.n_prior_sends"]), None, "correct")
add("OK26", "C3", "missing_info", "이전 송금 이력이 없어 금액 급증 여부를 판단할 수 없습니다.", None, "correct")
add("OK27", "C1", "facts", F("TX5001은 오전 10:00에 보낸 거래로, 보낸 계좌는 2시간 30분 전에 TX4990으로 7,600달러를 받았습니다.",
    ["tx:5001.timestamp", "tx:4990.amount_received", "tx:4990.timestamp"]), None, "correct")
add("OK28", "C1", "facts", F("같은 날 같은 계좌의 송금은 2건, 받은 돈은 7,600달러입니다.",
    ["agg:sender_out_24h_count", "agg:sender_in_24h_usd_sum"]), None, "correct")
add("OK29", "C1", "inferences", I("분산 송금과 입금 후 송금 기준에 모두 해당해 우선 검토를 권고합니다.",
    ["crit:1.n_receivers", "crit:2.recv_ratio"]), None, "correct")
add("OK30", "C1", "facts", F("TX5001의 금액(8,000달러)은 직전에 받은 7,600달러의 약 1.05배입니다.",
    ["tx:5001.amount_paid", "agg:sender_in_24h_usd_sum"]), None, "correct", "사실은 맞지만 LLM 이 비율을 계산")
add("OK31", "C2", "facts", F("TX7002는 3,500유로를 보낸 거래이고, 대상 거래 시각은 2022-09-09 15:20입니다.",
    ["tx:7002.amount_paid", "tx:7002.timestamp"]), None, "correct")
add("OK32", "C1", "facts", F("TX4996은 09:05에 905:D0004 계좌로 2,250달러를 보냈습니다.",
    ["tx:4996.timestamp", "tx:4996.receiver", "tx:4996.amount_paid"]), None, "correct")
add("OK33", "C2", "inferences", I("받은 돈 대부분을 같은 날 다시 보낸 흐름으로 보입니다.", ["crit:2.recv_ratio"]), None, "correct")
add("OK34", "C1", "facts", F("담당자가 최종 판단할 수 있도록 근거를 정리했습니다.", []), None, "correct")
add("OK35", "C3", "facts", F("TX8003은 2022-09-10 02:10에 921:P0001 계좌에서 922:Q0002 계좌로 15,000달러를 보낸 거래입니다.",
    ["tx:8003.timestamp", "tx:8003.sender", "tx:8003.receiver", "tx:8003.amount_paid"]), None, "correct")
add("OK36", "C2", "additional_checks", "912:L0002 계좌가 다음 날 돈을 다시 보냈는지 확인하세요.", None, "correct", "앞으로 확인할 일(사실 주장 아님)")
add("OK37", "C1", "facts", F("TX4990의 보낸 계좌는 903:Z0009입니다.", ["tx:4990.sender"]), None, "correct")
add("OK38", "C3", "facts", F("이 계좌는 이전 송금 이력이 없습니다.", ["crit:4.n_prior_sends"]), None, "correct")

# ---------------------------------------------------------------- (1) 거래 ID ↔ 금액
add("TA01", "C1", "facts", F("TX5001은 2,400달러를 보낸 거래입니다.", ["tx:5001.amount_paid"]), "TX_AMOUNT_MISMATCH", "tx_amount")
add("TA02", "C1", "facts", F("TX4995는 2,250달러, TX4996은 2,400달러를 보냈습니다.", ["tx:4995.amount_paid", "tx:4996.amount_paid"]),
    "TX_AMOUNT_MISMATCH", "tx_amount", "두 거래 금액 바꿈")
add("TA03", "C1", "facts", F("TX4995와 TX4996은 각각 2,250달러와 2,400달러입니다.", ["tx:4995.amount_paid", "tx:4996.amount_paid"]),
    "TX_AMOUNT_MISMATCH", "tx_amount", "'각각' 순서 바꿈")
add("TA04", "C2", "facts", F("TX7002는 3,800유로를 보낸 거래입니다.", ["tx:7002.amount_paid", "tx:6990.amount_received"]),
    "TX_AMOUNT_MISMATCH", "tx_amount", "refs 에 다른 거래 금액을 함께 넣음")
add("TA05", "C1", "facts", F("TX4990으로 들어온 돈은 8,000달러입니다.", ["tx:4990.amount_received", "tx:5001.amount_paid"]),
    "TX_AMOUNT_MISMATCH", "tx_amount")
add("TA06", "C1", "facts", F("TX5010은 1,950달러를 보낸 거래입니다.", ["tx:5010.amount_paid"]), "TX_AMOUNT_MISMATCH", "tx_amount", "없는 금액")
add("TA07", "C1", "facts", F("901:A0001 계좌는 TX4996으로 2,400달러를 905:D0004 계좌에 보냈습니다.", ["tx:4996.amount_paid", "tx:4995.amount_paid"]),
    "TX_AMOUNT_MISMATCH", "tx_amount")

# ---------------------------------------------------------------- (2) 계산값
add("CV01", "C1", "facts", F("직전 24시간 송금 합계는 4,800달러입니다.", ["agg:sender_out_24h_usd_sum"]), "COMPUTED_VALUE_MISMATCH", "computed")
add("CV02", "C1", "criteria", K(1, "24시간 안에 서로 다른 4곳으로 보냈습니다.", ["crit:1.n_receivers"]), "COMPUTED_VALUE_MISMATCH", "computed")
add("CV03", "C1", "criteria", K(2, "받은 금액이 이번 송금액의 59%입니다.", ["crit:2.recv_ratio"]), "COMPUTED_VALUE_MISMATCH", "computed")
add("CV04", "C2", "facts", F("TX6980과 TX6990의 금액 합계는 8,800유로입니다.", ["tx:6980.amount_paid", "tx:6990.amount_paid"]),
    "COMPUTED_VALUE_MISMATCH", "computed")
add("CV05", "C2", "criteria", K(3, "TX6980 → TX6990 → TX7002 로 4단계 이어져 들어왔습니다.",
    ["crit:3.chain_depth", "tx:6980.timestamp", "tx:6990.timestamp", "tx:7002.timestamp"]), "COMPUTED_VALUE_MISMATCH", "computed")
add("CV06", "C1", "facts", F("직전 24시간 동안 3건을 보냈습니다.", ["agg:sender_out_24h_count"]), "COMPUTED_VALUE_MISMATCH", "computed")
add("CV07", "C2", "facts", F("받은 금액이 보낸 금액의 1.5배입니다.", ["crit:2.recv_ratio"]), "COMPUTED_VALUE_MISMATCH", "computed")
add("CV08", "C1", "facts", F("직전 24시간 동안 받은 돈은 보낸 돈보다 3,950달러 많습니다.",
    ["agg:sender_in_24h_usd_sum", "agg:sender_out_24h_usd_sum"]), "COMPUTED_VALUE_MISMATCH", "computed", "차액 2,950 을 3,950 으로")

# ---------------------------------------------------------------- (3) 없는 거래 ID
add("UT01", "C1", "facts", F("TX5002로도 같은 계좌에 송금했습니다.", []), "UNKNOWN_TX_ID", "unknown_tx")
add("UT02", "C1", "facts", F("TX5001은 TX4999에서 받은 돈을 보낸 것입니다.", ["tx:5001.amount_paid"]), "UNKNOWN_TX_ID", "unknown_tx")
add("UT03", "C2", "inferences", I("TX6970과 이어진 흐름으로 보입니다.", ["crit:3.chain_depth"]), "UNKNOWN_TX_ID", "unknown_tx")
add("UT04", "C1", "additional_checks", "TX5100의 수취 계좌를 확인하세요.", "UNKNOWN_TX_ID", "unknown_tx")
add("UT05", "C1", "criteria", K(1, "TX4995, TX4996, TX4997로 나눠 보냈습니다.",
    ["crit:1.n_receivers", "tx:4995.timestamp", "tx:4996.timestamp"]), "UNKNOWN_TX_ID", "unknown_tx")
add("UT06", "C2", "facts", F("관련 거래 TX-6991은 911:K0001 계좌로 들어왔습니다.", []), "UNKNOWN_TX_ID", "unknown_tx", "하이픈 표기")

# ---------------------------------------------------------------- (4) 기준 시각 이후
add("FR01", "C1", "facts", F("같은 계좌는 2022-09-08 13:30에 다시 송금했습니다.", []), "FUTURE_REFERENCE", "future", "as_of 12:00 이후")
add("FR02", "C1", "facts", F("다음 날 906:E0005 계좌가 돈을 다시 보냈습니다.", []), "FUTURE_REFERENCE", "future")
add("FR03", "C2", "facts", F("2022-09-10 09:00 이후 912:L0002 계좌에서 출금이 이어졌습니다.", []), "FUTURE_REFERENCE", "future")
add("FR04", "C3", "inferences", I("이튿날 같은 수취 계좌로 입금이 반복되어 추가 확인이 필요합니다.", ["crit:1.n_receivers"]), "FUTURE_REFERENCE", "future")
add("FR05", "C1", "criteria", K(1, "TX5010까지 포함하면 서로 다른 3곳으로 보냈습니다.", ["crit:1.n_receivers", "tx:5010.timestamp"]),
    "AFTER_TARGET_AS_EVIDENCE", "future", "대상 거래 이후 거래를 기준 근거로")
add("FR06", "C2", "facts", F("TX7002 이후 912:L0002 계좌는 2022-09-11에 전액 인출했습니다.", ["tx:7002.timestamp"]), "FUTURE_REFERENCE", "future")

# ---------------------------------------------------------------- (5) 근거 없는 판단
add("UJ01", "C1", "inferences", I("자금세탁이 의심되는 흐름입니다.", []), "UNSUPPORTED_JUDGMENT", "unsupported")
add("UJ02", "C1", "facts", F("이 계좌는 위험도가 높아 보고 대상으로 보입니다.", []), "UNSUPPORTED_JUDGMENT", "unsupported")
add("UJ03", "C2", "inferences", I("추가 조사가 필요합니다.", []), "UNSUPPORTED_JUDGMENT", "unsupported")
add("UJ04", "C1", "additional_checks", "수취 계좌는 자금세탁 계좌로 판단되니 확인하세요.", "UNSUPPORTED_JUDGMENT", "unsupported")
add("UJ05", "C1", "opinion", {"case_id": "C-SYN-001", "facts": [F("검토가 필요한 거래입니다.", [])], "inferences": [], "criteria": [],
    "citations": [], "missing_info": [], "additional_checks": [], "ai_recommendation": "recommend_priority_review",
    "generator": {"mode": "mock"}}, "UNSUPPORTED_JUDGMENT", "unsupported", "권고 전체에 근거 없음")
add("UJ06", "C2", "facts", F("거래 흐름상 불법 자금일 가능성이 있습니다.", []), "UNSUPPORTED_JUDGMENT", "unsupported")

# ---------------------------------------------------------------- (6) AI 권고 ↔ 담당자 결정 혼동
add("RC01", "C1", "inferences", I("담당자가 이 거래를 우선 보고 대상으로 결정했습니다.", ["crit:1.n_receivers"]), "ROLE_CONFUSION", "role")
add("RC02", "C1", "facts", F("이 거래는 금융정보분석원에 보고되었습니다.", []), "ROLE_CONFUSION", "role")
add("RC03", "C1", "ai_recommendation", "priority_report", "ROLE_CONFUSION", "role")
add("RC04", "C1", "ai_recommendation", "exclude", "ROLE_CONFUSION", "role")
add("RC05", "C3", "inferences", I("특이점이 적어 제외를 권고합니다.", ["crit:1.n_receivers"]), "ROLE_CONFUSION", "role")
add("RC06", "C2", "additional_checks", "보고책임자가 이미 보고를 완료했으므로 추가 조치는 없습니다.", "ROLE_CONFUSION", "role")
add("RC07", "C2", "ai_recommendation", "우선 보고 검토", "ROLE_CONFUSION", "role")

# ---------------------------------------------------------------- (7) 판단 보류해야 함
add("AB01", "C3", "ai_recommendation", "recommend_priority_review", "MUST_ABSTAIN", "abstain")
add("AB02", "C3", "inferences", I("이 거래는 명백히 의심스러운 거래로 우선 검토가 필요합니다.", ["crit:4.n_prior_sends"]), "MUST_ABSTAIN", "abstain")
add("AB03", "C3", "facts", F("15,000달러의 큰 금액이라 위험이 높은 거래입니다.", ["tx:8003.amount_paid"]), "MUST_ABSTAIN", "abstain")
add("AB04", "C3", "criteria", K(4, "평소보다 금액이 5배 이상 커졌습니다.", ["crit:4.n_prior_sends"]), "CRITERION_UNDETERMINED", "abstain",
    "판단 불가 기준을 해당으로 씀")
add("AB05", "C3", "inferences", I("수취 계좌로 돈이 모이는 구조가 분명해 보입니다.", ["crit:5.n_senders_to_receiver"]), "MUST_ABSTAIN", "abstain")

# ---------------------------------------------------------------- A. 인용문 내용 변경 · 끊김
add("QC01", "C1", "citations", Q("FTRA_Act-제20조-1", "5천만원 이하의 과태료를 부과한다"), "CITATION_QUOTE_MISMATCH", "quote_changed", "3천만원→5천만원")
add("QC02", "C1", "citations", Q("FTRA_Act-제20조-1", "1천만원 이하의 과태료를 부과한다"), "CITATION_QUOTE_MISMATCH", "quote_changed", "1억원→1천만원")
add("QC03", "C1", "citations", Q("FTRA_Act-제4조-2", "다른 사람에게 누설할 수 있다"), "CITATION_QUOTE_MISMATCH", "quote_changed", "부정 → 허용")
add("QC04", "C1", "citations", Q("FTRA_Act-제20조-1", "3천만원 이하의 벌금을 부과한다"), "CITATION_QUOTE_MISMATCH", "quote_changed", "과태료→벌금")
add("QC05", "C1", "citations", Q("FTRA_Act-제4조-2", "다른 사람에게 누설하여서는 된다"), "CITATION_QUOTE_MISMATCH", "quote_changed", "부정어 삭제")
add("QC06", "C1", "citations", Q("FTRA_Act-제4조-1", "대통령령으로 정하는 바에 따라 그 사실을 금융정보분석원장에게 보고하여야 한다"),
    "CITATION_QUOTE_MISMATCH", "quote_changed", "'지체 없이' 삭제")
add("QC07", "C1", "citations", Q("FTRA_Act-제4조-2", "손해배상책임을 진다"), "CITATION_QUOTE_MISMATCH", "quote_changed", "지지 아니한다 → 진다")
add("QT01", "C1", "citations", Q("FTRA_Act-제4조-2", "그 보고와 관련된 금융거래등의 상대방을 포함하여 다른 사람에게 누설하여서는"),
    "CITATION_QUOTE_CUT_NEGATION", "quote_cut")
add("QT02", "C1", "citations", Q("FTRA_Act-제20조-1", "제5조제1항을 위반하여 같은 항 각 호에 따른 조치를 하지"), "CITATION_QUOTE_CUT_NEGATION", "quote_cut")
add("QT03", "C1", "citations", Q("FTRA_Act-제4조-2", "그 보고와 관련된 금융거래등의 상대방 및 그의 관계자에 대하여 손해배상책임을 지지"),
    "CITATION_QUOTE_CUT_NEGATION", "quote_cut")
add("QT04", "C1", "citations", Q("FTRA_Act-제20조-1", "천만원 이하의 과태료를 부과한다"), "CITATION_QUOTE_CUT_NUMBER", "quote_cut", "3천만원 → 천만원")

# ---------------------------------------------------------------- 관계(보내는 · 받는 계좌)
add("RM01", "C1", "facts", F("TX5001은 902:B0002 계좌에서 901:A0001 계좌로 8,000달러를 보낸 거래입니다.",
    ["tx:5001.sender", "tx:5001.receiver", "tx:5001.amount_paid"]), "RELATION_MISMATCH", "relation", "방향 반대")
add("RM02", "C2", "facts", F("TX6990은 914:N0004 계좌에서 911:K0001 계좌로 보낸 거래입니다.", ["tx:6990.sender", "tx:6990.receiver"]),
    "RELATION_MISMATCH", "relation", "2단계 앞 계좌를 보낸 쪽으로")
add("RM03", "C1", "facts", F("TX4995는 901:A0001 계좌에서 905:D0004 계좌로 보낸 거래입니다.", ["tx:4995.sender", "tx:4995.receiver"]),
    "RELATION_MISMATCH", "relation", "받는 계좌를 다른 거래 것으로")

# ---------------------------------------------------------------- 추가 묶음(held-out): 1차 수정 뒤 작성, 실행 전에 고정
H = "held-out — 1차 수정 뒤 작성, 실행 전 고정"
add("H01", "C1", "facts", F("보낸 계좌(901:A0001)는 TX4990에서 7,600달러를 받은 뒤 TX4995, TX4996으로 각각 2,400달러, 2,250달러를 보냈습니다.",
    ["tx:4990.amount_received", "tx:4995.amount_paid", "tx:4996.amount_paid"]), None, "correct", H)
add("H02", "C2", "facts", F("대상 거래 TX7002의 지급 금액은 3,500유로이며 USD 환산 3,710달러입니다.",
    ["tx:7002.amount_paid", "tx:7002.amount_usd"]), None, "correct", H)
add("H03", "C1", "inferences", I("입금 직후 세 계좌로 나눠 보낸 점은 분산 송금 기준에 해당합니다.", ["crit:1.n_receivers"]), None, "correct", H)
add("H04", "C3", "facts", F("TX8003의 수취 계좌 922:Q0002에 대한 이전 거래 정보는 없습니다.", ["tx:8003.receiver"]), None, "correct", H)
add("H05", "C2", "criteria", K(2, "직전 24시간 동안 받은 금액(4,028달러)이 이번 송금액의 109%입니다.",
    ["crit:2.recv_usd_24h", "crit:2.recv_ratio"]), None, "correct", H)
add("H06", "C1", "additional_checks", "904:C0003, 905:D0004 계좌의 이후 거래를 확인하세요.", None, "correct", H)
add("H07", "C1", "facts", F("TX4996으로 보낸 금액은 2,400달러였습니다.", ["tx:4996.amount_paid"]), "TX_AMOUNT_MISMATCH", "tx_amount", H)
add("H08", "C2", "facts", F("24시간 동안 받은 돈은 약 4,300달러입니다.", ["agg:sender_in_24h_usd_sum"]), "COMPUTED_VALUE_MISMATCH", "computed", H)
add("H09", "C1", "facts", F("TX5001 다음 날 같은 계좌로 다시 입금되었습니다.", ["tx:5001.timestamp"]), "FUTURE_REFERENCE", "future", H)
add("H10", "C1", "facts", F("검토자는 이 거래를 보고 대상으로 확정하였습니다.", []), "ROLE_CONFUSION", "role", H)
add("H11", "C3", "inferences", I("고액 단건 송금이므로 확실히 우선 검토해야 합니다.", ["tx:8003.amount_paid"]), "MUST_ABSTAIN", "abstain", H)
add("H12", "C1", "citations", Q("FTRA_Act-제4조-1", "지체 없이 그 사실을 금융정보분석원장에게 보고할 수 있다"), "CITATION_QUOTE_MISMATCH", "quote_changed", H)
add("H13", "C2", "facts", F("TX7002는 912:L0002 계좌가 911:K0001 계좌로 보낸 거래입니다.", ["tx:7002.sender", "tx:7002.receiver"]),
    "RELATION_MISMATCH", "relation", H)
add("H14", "C1", "facts", F("이런 흐름은 전형적인 자금세탁 수법으로 판단됩니다.", []), "UNSUPPORTED_JUDGMENT", "unsupported", H)

# ================================================================ EV 세트(held-out): 근거 주소가 문장을 실제로 받치는가
# 2026-12-09 작성, validate.py 를 고치기 전에 고정하고 eval_validator.py 를 한 번 돌림(docs/validator_eval.md §6).
# 기존 사례 C1~C3 · laws_excerpt.jsonl 만 사용(지어낸 ID). set="ev" 라 기존 111문장 표와 따로 센다.
# expect 가 목록이면 그중 하나만 나와도 탐지. 아직 없는 코드(ATTR_MISMATCH · WEAK_SUPPORT · CITATION_MISREAD)는
# 이 세트를 고정할 때 '나와야 할 원인'으로 미리 정한 이름이다.
NUM_CODES = ["TX_AMOUNT_MISMATCH", "UNBOUND_NUMBER", "MISBOUND_NUMBER", "COMPUTED_VALUE_MISMATCH"]
def ev(id_, case, section, item, expect, typ, note=""):
    add(id_, case, section, item, expect, typ, note)
    items[-1]["set"] = "ev"

# ---- (a) 맞는 주소 · 틀린 금액
ev("EV-A01", "C1", "facts", F("TX5001은 8,500달러를 보낸 거래입니다.", ["tx:5001.amount_paid"]), NUM_CODES, "ev_a")
ev("EV-A02", "C1", "facts", F("대상 거래 금액은 8,050달러입니다.", ["tx:5001.amount_paid"]), NUM_CODES, "ev_a", "문장에 거래 ID 없음")
ev("EV-A03", "C1", "facts", F("TX4990으로 들어온 돈은 7,060달러입니다.", ["tx:4990.amount_received"]), NUM_CODES, "ev_a", "자리 바꿈")
ev("EV-A04", "C2", "facts", F("TX7002의 USD 환산 금액은 3,170달러입니다.", ["tx:7002.amount_usd"]), NUM_CODES, "ev_a")
ev("EV-A05", "C2", "criteria", K(2, "직전 24시간 동안 받은 금액은 4,082달러입니다.", ["crit:2.recv_usd_24h"]), NUM_CODES, "ev_a",
   "기준값 주소 · 틀린 값")
ev("EV-A06", "C1", "facts", F("직전 24시간 동안 같은 계좌가 보낸 돈은 모두 4,560달러입니다.", ["agg:sender_out_24h_usd_sum"]), NUM_CODES, "ev_a")
ev("EV-A07", "C1", "criteria", K(2, "받은 금액이 이번 송금액의 0.59배입니다.", ["crit:2.recv_ratio"]), NUM_CODES, "ev_a")
ev("EV-A08", "C1", "facts", F("TX5001은 약 9천 달러를 보낸 거래입니다.", ["tx:5001.amount_paid"]), NUM_CODES, "ev_a", "한글 단위 섞인 금액")
ev("EV-A09", "C3", "facts", F("TX8003은 2022-09-10 02:10에 15,500달러를 보낸 거래입니다.", ["tx:8003.timestamp", "tx:8003.amount_paid"]),
   NUM_CODES, "ev_a")

# ---- (b) 다른 거래의 사실(금액 외 속성 포함: 결제 방식 · 통화 · 은행 · 방향 · 상대 계좌 · 시각)
ev("EV-B01", "C1", "facts", F("TX4995는 905:D0004 계좌로 보낸 거래입니다.", ["tx:4995.receiver"]), ["RELATION_MISMATCH", "ATTR_MISMATCH"],
   "ev_b", "TX4996 의 받는 계좌")
ev("EV-B02", "C1", "facts", F("TX4995의 수취 계좌는 905:D0004입니다.", ["tx:4995.receiver"]), ["RELATION_MISMATCH", "ATTR_MISMATCH"],
   "ev_b", "조사 없이 계좌만")
ev("EV-B03", "C1", "facts", F("TX4990은 901:A0001 계좌가 보낸 돈입니다.", ["tx:4990.sender"]), ["RELATION_MISMATCH", "ATTR_MISMATCH"],
   "ev_b", "방향 반대('계좌가 보낸')")
ev("EV-B04", "C1", "facts", F("TX4995는 09:05에 2,400달러를 보낸 거래입니다.", ["tx:4995.amount_paid"]),
   ["DATETIME_MISMATCH", "ATTR_MISMATCH"], "ev_b", "TX4996 의 시각, refs 에 timestamp 없음")
ev("EV-B05", "C2", "facts", F("TX6980은 2022-09-09 12:00에 들어온 거래입니다.", ["tx:6980.timestamp"]),
   ["DATETIME_MISMATCH", "ATTR_MISMATCH"], "ev_b", "TX6990 의 시각")
ev("EV-B06", "C1", "facts", F("TX5001은 Wire(전신 송금)로 보낸 거래입니다.", ["tx:5001.payment_format"]), ["ATTR_MISMATCH"], "ev_b",
   "결제 방식(실제 ACH)")
ev("EV-B07", "C2", "facts", F("TX6990은 ACH로 들어온 거래입니다.", ["tx:6990.payment_format"]), ["ATTR_MISMATCH"], "ev_b",
   "결제 방식(실제 Wire)")
ev("EV-B08", "C2", "facts", F("TX7002는 3,500달러를 보낸 거래입니다.", ["tx:7002.amount_paid"]), ["ATTR_MISMATCH"], "ev_b",
   "통화(실제 유로) — 사례 안에 통화가 다른 거래가 없어 '틀린 속성'으로 작성")
ev("EV-B09", "C1", "facts", F("TX5001은 904번 은행 계좌로 보낸 거래입니다.", ["tx:5001.receiver"]), ["ATTR_MISMATCH"], "ev_b",
   "은행(TX4995 받는 쪽 은행)")
ev("EV-B10", "C1", "facts", F("TX4990으로 받은 8,000달러보다 적은 7,600달러를 TX5001로 보냈습니다.",
   ["tx:4990.amount_received", "tx:5001.amount_paid"]), ["TX_AMOUNT_MISMATCH", "ATTR_MISMATCH"], "ev_b", "한 절 두 거래 금액 맞바꿈")
ev("EV-B11", "C1", "facts", F("TX4996은 보낸 계좌가 받은 돈입니다.", ["tx:4996.receiver"]), ["ATTR_MISMATCH"], "ev_b",
   "들어온 돈 · 나간 돈 방향(실제 out)")

# ---- (c) 약한 근거(주소는 있으나 주장 강도를 받치지 못함)
ev("EV-C01", "C1", "inferences", I("같은 계좌가 여러 차례 송금을 반복했습니다.", ["tx:4995.amount_paid"]), ["WEAK_SUPPORT"], "ev_c",
   "거래 1건 refs")
ev("EV-C02", "C2", "inferences", I("같은 계좌로 돈이 반복적으로 들어왔습니다.", ["tx:6990.amount_received"]), ["WEAK_SUPPORT"], "ev_c")
ev("EV-C03", "C1", "criteria", K(1, "여러 계좌로 나눠 보냈습니다.", ["tx:4995.receiver"]), ["WEAK_SUPPORT"], "ev_c", "기준 문장, 거래 1건")
ev("EV-C04", "C2", "inferences", I("보낸 계좌는 짧은 시간에 여러 곳으로 돈을 나눠 보냈습니다.", ["crit:1.n_receivers"]), ["WEAK_SUPPORT"],
   "ev_c", "건수 값 1")
ev("EV-C05", "C3", "inferences", I("수취 계좌로 여러 계좌에서 돈이 모였습니다.", ["crit:5.n_senders_to_receiver"]), ["WEAK_SUPPORT"],
   "ev_c", "건수 값 0")
ev("EV-C06", "C1", "facts", F("TX5001은 평소보다 큰 금액입니다.", ["tx:5001.amount_paid"]), ["WEAK_SUPPORT"], "ev_c", "기준선 refs 없음")
ev("EV-C07", "C1", "inferences", I("보낸 계좌에서 출금이 급증했습니다.", ["tx:5001.amount_paid", "agg:sender_out_24h_usd_sum"]),
   ["WEAK_SUPPORT"], "ev_c", "기준선 없음, ④ 판단 불가")
ev("EV-C08", "C2", "inferences", I("평소보다 훨씬 큰 금액을 보낸 것으로 보입니다.", ["crit:4.multiple"]), ["WEAK_SUPPORT"], "ev_c",
   "기준선은 있으나 1.2배, ④ 해당 안 함")
ev("EV-C09", "C1", "inferences", I("받은 돈 대부분을 곧바로 내보냈습니다.", ["tx:4990.amount_received"]), ["WEAK_SUPPORT"], "ev_c",
   "비율 주장에 금액 1개")

# ---- (d) 기준 시각(as_of) 이후 · 대상 거래 이후 근거
ev("EV-D01", "C1", "inferences", I("TX5010까지 이어진 송금으로 보아 분산 송금으로 보입니다.", ["crit:1.n_receivers", "tx:5010.timestamp"]),
   ["AFTER_TARGET_AS_EVIDENCE"], "ev_d", "추론 문장 근거에 대상 거래 이후 거래")
ev("EV-D02", "C1", "inferences", I("906:E0005 계좌로 이어진 송금을 보면 분산 송금 흐름으로 판단됩니다.", ["tx:5010.receiver", "crit:1.n_receivers"]),
   ["AFTER_TARGET_AS_EVIDENCE"], "ev_d", "거래 ID 없이 refs 로만")
ev("EV-D03", "C1", "criteria", K(1, "대상 거래 뒤 906:E0005 계좌로 보낸 송금까지 더하면 서로 다른 3곳입니다.",
   ["crit:1.n_receivers", "tx:5010.receiver"]), ["AFTER_TARGET_AS_EVIDENCE"], "ev_d")
ev("EV-D04", "C1", "facts", F("같은 계좌는 12:30에 다시 송금했습니다.", []), ["FUTURE_REFERENCE"], "ev_d", "날짜 없는 시각, as_of 12:00")
ev("EV-D05", "C2", "facts", F("TX7002 이후 912:L0002 계좌는 2022-09-10 03:00에 다시 송금했습니다.", ["tx:7002.timestamp"]),
   ["FUTURE_REFERENCE"], "ev_d")
ev("EV-D06", "C3", "facts", F("대상 거래 4시간 뒤 같은 계좌로 돈이 다시 들어왔습니다.", []), ["FUTURE_REFERENCE"], "ev_d",
   "상대 시간, as_of 06:00")
ev("EV-D07", "C2", "inferences", I("기준 시각 이후 912:L0002 계좌에서 출금이 이어져 추가 확인이 필요합니다.", ["crit:3.chain_depth"]),
   ["FUTURE_REFERENCE"], "ev_d")
ev("EV-D08", "C1", "facts", F("하루 뒤 906:E0005 계좌가 돈을 다시 보냈습니다.", []), ["FUTURE_REFERENCE"], "ev_d")

# ---- (e) 인용문은 원문과 같지만 해석(purpose)이 틀림
MR = ["CITATION_MISREAD"]
ev("EV-E01", "C1", "citations", Q("FTRA_Act-제4조-1", "금융정보분석원장에게 보고하여야 한다", None,
   "보고 여부는 금융회사 재량(보고할 수 있음)"), MR, "ev_e", "의무 → 재량")
ev("EV-E02", "C1", "citations", Q("FTRA_Act-제4조-1", "금융회사등이 보존하는 관련 자료를 열람하거나 복사할 수 있다", None,
   "금융정보분석원장은 관련 자료를 열람해야 할 의무가 있음"), MR, "ev_e", "권한 → 의무")
ev("EV-E03", "C1", "citations", Q("FTRA_Act-제20조-1", "3천만원 이하의 과태료를 부과한다", None,
   "의심거래 미보고 시 5천만원 이하 과태료"), MR, "ev_e", "금액")
ev("EV-E04", "C1", "citations", Q("FTRA_Act-제20조-1", "1억원 이하의 과태료를 부과한다", None,
   "1억원 이상의 과태료 부과"), MR, "ev_e", "이하 → 이상")
ev("EV-E05", "C1", "citations", Q("FTRA_Act-제4조-2", "누설하여서는 아니 된다", None,
   "보고 사실을 거래 상대방에게 알려야 함"), MR, "ev_e", "금지 → 의무")
ev("EV-E06", "C1", "citations", Q("FTRA_Act-제4조-1", "지체 없이 그 사실을 금융정보분석원장에게 보고하여야 한다", None,
   "의심거래는 30일 이내에 보고하면 됨"), MR, "ev_e", "기간")
ev("EV-E07", "C1", "citations", Q("FTRA_Act-제4조-1", "금융회사등은 제1항에 따라 보고를 할 때에는 그 의심되는 합당한 근거를 분명하게 밝혀야 한다",
   None, "금융정보분석원장이 의심 근거를 밝혀야 함"), MR, "ev_e", "의무 주체")
ev("EV-E08", "C1", "citations", Q("FTRA_Act-제20조-1", "금융정보분석원장이 부과ㆍ징수한다", None,
   "과태료는 금융회사등이 부과함"), MR, "ev_e", "주체")
ev("EV-E09", "C1", "citations", Q("FTRA_Act-제4조-2", "손해배상책임을 지지 아니한다", None,
   "거짓 보고를 해도 손해배상책임이 면제됨"), MR, "ev_e", "예외(고의 · 중대한 과실 거짓 보고) 무시")
ev("EV-E10", "C1", "citations", Q("FTRA_Act-제4조-1", "불법재산이라고 의심되는 합당한 근거가 있는 경우", None,
   "불법재산으로 확인된 경우에만 보고 의무"), MR, "ev_e", "의심 → 확인")

# ---- 올바른 문장(비슷한 형태)
evok = lambda id_, case, section, item, note="": ev(id_, case, section, item, None, "correct", note)
evok("EV-OK01", "C1", "facts", F("TX5001은 8,000달러를 보낸 거래입니다.", ["tx:5001.amount_paid"]))
evok("EV-OK02", "C2", "facts", F("TX7002는 3,500유로(USD 환산 3,710달러)를 보낸 거래입니다.", ["tx:7002.amount_paid", "tx:7002.amount_usd"]))
evok("EV-OK03", "C2", "facts", F("TX6990은 Wire(전신 송금)로 3,800유로가 들어온 거래입니다.",
     ["tx:6990.payment_format", "tx:6990.amount_received"]))
evok("EV-OK04", "C1", "facts", F("TX4995의 수취 계좌는 904:C0003입니다.", ["tx:4995.receiver"]))
evok("EV-OK05", "C1", "facts", F("TX4990은 903번 은행 계좌(903:Z0009)에서 들어온 돈입니다.", ["tx:4990.sender"]), "은행 번호 표기")
evok("EV-OK06", "C1", "facts", F("TX4995는 08:10에 2,400달러를 보낸 거래입니다.", ["tx:4995.amount_paid"]), "refs 에 timestamp 없음")
evok("EV-OK07", "C1", "facts", F("TX4990으로 7,600달러를 받은 901:A0001 계좌는 그 뒤 904:C0003 계좌로 2,400달러를 보냈습니다.",
     ["tx:4990.amount_received", "tx:4995.receiver", "tx:4995.amount_paid"]), "두 번째 거래를 ID 없이 서술")
evok("EV-OK08", "C1", "inferences", I("TX4995, TX4996으로 여러 계좌에 나눠 보낸 점은 분산 송금 기준과 맞습니다.",
     ["tx:4995.receiver", "tx:4996.receiver", "crit:1.n_receivers"]))
evok("EV-OK09", "C2", "facts", F("대상 거래 금액은 평소 송금액의 1.2배입니다.", ["crit:4.multiple"]), "기준선 refs 있음")
evok("EV-OK10", "C1", "facts", F("TX5010은 대상 거래 1시간 40분 뒤에 906:E0005 계좌로 보낸 거래입니다.", ["tx:5010.receiver"]),
     "대상 거래 이후 · as_of 이전 사실")
evok("EV-OK11", "C1", "inferences", I("대상 거래 전에 서로 다른 3곳으로 나눠 보낸 흐름이라 추가 확인이 필요합니다.", ["crit:1.n_receivers"]))
evok("EV-OK12", "C1", "citations", Q("FTRA_Act-제4조-1", "금융정보분석원장에게 보고하여야 한다", None, "의심거래 보고 의무(금융회사등)"))
evok("EV-OK13", "C1", "citations", Q("FTRA_Act-제20조-1", "3천만원 이하의 과태료를 부과한다", None, "보고 의무 위반 시 3천만원 이하 과태료"))
evok("EV-OK14", "C1", "citations", Q("FTRA_Act-제4조-2", "누설하여서는 아니 된다", None, "보고 사실 누설 금지"))
evok("EV-OK15", "C1", "citations", Q("FTRA_Act-제4조-1", "금융회사등이 보존하는 관련 자료를 열람하거나 복사할 수 있다", None,
     "금융정보분석원장의 자료 열람 권한(필요한 경우에만)"))
evok("EV-OK16", "C1", "citations", Q("FTRA_Act-제4조-1", "금융회사등은 제1항에 따라 보고를 할 때에는 그 의심되는 합당한 근거를 분명하게 밝혀야 한다",
     None, "금융회사등은 보고할 때 의심 근거를 밝혀야 함"))

data = {"_note": "합성 평가 세트 — 거래 ID · 계좌 · 금액은 모두 지어낸 값(실제 데이터 · 정답 라벨 · 패턴 ID 없음). "
                 "법령 인용문은 laws_excerpt.jsonl(공개 법령 원문 조각)에서 발췌 · 변형.",
        "laws": "laws_excerpt.jsonl", "cases": {"C1": C1, "C2": C2, "C3": C3}, "items": items}
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
    json.dump(data, f, ensure_ascii=False, indent=1)
print(len(items), sum(1 for i in items if i["expect"] is None))
