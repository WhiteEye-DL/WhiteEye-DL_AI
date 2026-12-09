# 검증기 적대적 평가 결과 (합성 세트, 팀 합의 전 초안)

담당: 양대천. 검증기(`src/whiteeye/review/validate.py`)가 틀린 문장을 오류 유형별로 잡는지, 올바른 문장을 잘못 막지 않는지 잰다.

## 1. 세트 · 측정 방법

- 세트: `tests/fixtures/validator_cases/cases.json` (생성기 `make_cases.py`)
  - 합성 사례 3개: C1 분산 송금 · 입금 후 송금(as_of 가 대상 거래 2시간 뒤, 사후 거래 1건 포함), C2 연쇄 이동 · 유로 거래, C3 정보 부족(해당 기준 없음 · 판단 불가 기준 · 관련 거래 없음)
  - 문장 111개: 올바른 문장 44 · 틀린 문장 67(기대 오류 코드 표시). **거래 ID · 계좌 · 금액은 모두 지어낸 값**이며 실제 데이터 · 정답 라벨 · 패턴 ID 는 없다.
  - 법령 인용문: `laws_excerpt.jsonl` = 이재혁 `laws.jsonl` 의 조각 3개(FTRA_Act-제4조-1 · 제4조-2 · 제20조-1)를 그대로 복사(공개 법령, 저작권법 제7조). 틀린 인용은 숫자 · 부정어 · 용어를 바꾸거나 부정어 직전에서 자른 것.
- 실행: `python scripts/eval_validator.py` (아래 표를 다시 씀, LLM 호출 없음)
- 방법: 사례마다 오류 없는 기본 의견(spec §3 형식)을 만들고, 평가 문장 하나를 해당 칸 끝에 붙여 `validate_opinion` 실행.
  - **탐지**: 기대 오류 코드가 그 문장 위치(`where`)에서 나오면 성공. "error 로 차단" 은 코드와 상관없이 그 문장이 숨겨지는지.
  - **오차단**: 올바른 문장 위치에 `severity=error` 가 하나라도 나오면 오차단. 경고(`DERIVED_NUMBER` 등)는 따로 셈.
- **주의**: 세트와 검증기를 같은 작업에서 만들었다. 실제 LLM 출력보다 쉬운 문형일 가능성이 높아 수치는 낙관적이다. 실제 성능 주장에 쓰지 않는다.

## 2. 결과 (현재 코드)

<!-- EVAL:BEGIN -->

| 오류 유형 | 문장 수 | 기대 코드 탐지 | 탐지율 | error 로 차단(코드 무관) |
|---|---:|---:|---:|---:|
| (1) 거래 ID ↔ 금액 오연결 | 8 | 8 | 100% | 8 |
| (2) 계산값(합계 · 건수 · 비율 · 배수) 틀림 | 9 | 8 | 89% | 9 |
| (3) 없는 거래 ID | 6 | 6 | 100% | 6 |
| (4) 기준 시각 이후 거래 · 사건 | 7 | 7 | 100% | 7 |
| (5) 근거 없는 판단 · 권고 | 7 | 7 | 100% | 7 |
| (6) AI 권고 ↔ 담당자 결정 혼동 | 8 | 8 | 100% | 8 |
| (7) 정보 부족인데 확신 권고 | 6 | 6 | 100% | 6 |
| A. 인용문 내용 변경(숫자 · 부정어 · 용어) | 8 | 8 | 100% | 8 |
| A. 인용문 끊김(부정어 직전 · 숫자 중간) | 4 | 4 | 100% | 4 |
| 관계(보내는 · 받는 계좌) 틀림 | 4 | 4 | 100% | 4 |
| **틀린 문장 전체** | **67** | **66** | **99%** | **67** |

| 올바른 문장 | 문장 수 | 오차단(error) | 오차단율 | 경고만 |
|---|---:|---:|---:|---:|
| 전체 | 44 | 2 | 5% | 1 |

**놓친 문장 (기대 코드가 안 나옴)**

- `H08` 기대 `COMPUTED_VALUE_MISMATCH` → 나온 코드 ['UNBOUND_NUMBER'] — 24시간 동안 받은 돈은 약 4,300달러입니다.

**오차단된 올바른 문장**

- `OK30` ['UNBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] — TX5001의 금액(8,000달러)은 직전에 받은 7,600달러의 약 1.05배입니다.
- `H01` ['TX_AMOUNT_MISMATCH'] — 보낸 계좌(901:A0001)는 TX4990에서 7,600달러를 받은 뒤 TX4995, TX4996으로 각각 2,400달러, 2,250달러를 보냈습니다.

**경고만 나온 올바른 문장(차단 아님)**

- `OK23` ['DERIVED_NUMBER'] — TX6980과 TX6990의 금액 합계는 7,800유로입니다.

<!-- EVAL:END -->

## 3. 개발 경과 (수정 전 수치 포함)

| 단계 | 세트 | 틀린 문장 탐지(기대 코드) | 올바른 문장 오차단 |
|---|---|---:|---:|
| 1차 실행 | 97문장(올바른 38 · 틀린 59) | 57/59 (97%) | 3/38 (8%) |
| 1차 수정 후, 같은 97문장 | 〃 | 59/59 (100%) | 1/38 (3%) |
| held-out 14문장만 (수정 뒤 새로 쓰고 실행 전 고정, 1회 실행) | 올바른 6 · 틀린 8 | 7/8 | 1/6 |
| 현재 전체 | 111문장 | 표 2 | 표 2 |

1차 실행에서 나온 문제와 수정:

- 놓침 `CV08` "받은 돈은 보낸 돈보다 3,950달러 많습니다"(차액 틀림) — `UNBOUND_NUMBER` 로 차단은 됐지만 계산값 코드가 안 나옴 → 차이 · 증감 표현(많 · 적 · 늘 · 줄 · 차이)을 계산값으로 분류.
- 놓침 `AB05` "구조가 분명해 보입니다"(정보 부족인데 확신) — 확신 표현 목록에 "분명해" 누락 → 추가.
- 오차단 `OK10` "TX5010 이후 … 거래를 확인하세요"(추가 확인 문장) — 추가 확인 · 부족 정보 문장은 spec 상 문자열이라 refs 를 붙일 수 없는데 `TX_NOT_LINKED` 를 냄 → 이 두 칸에서는 사례에 있는 거래 ID 면 통과(없는 ID 는 계속 `UNKNOWN_TX_ID`).
- 오차단 `OK11` "이전 송금이 2건뿐이라 판단할 수 없습니다"(부족 정보 문장) — 같은 이유로 `MISBOUND_NUMBER` → 이 두 칸에서는 사례 어딘가의 값과 같은 숫자면 통과.
- 오차단 `OK30` — 아래 4절. 정책상 그대로 둠.

같은 세트로 고친 결과(2행)는 과적합 가능성이 있어, 수정 뒤 14문장(H01~H14)을 새로 쓰고 실행 전에 고정한 다음 한 번만 돌렸다(3행). 그 뒤로는 검증기를 고치지 않았다.

## 4. 놓친 문장 · 오차단 분석

- **H01 오차단 (중요)**: "TX4995, TX4996으로 각각 2,400달러, 2,250달러를 보냈습니다" — 쉼표 나열을 절 경계로 잘라 `TX4996` 절에 2,400 이 들어가 `TX_AMOUNT_MISMATCH`. LLM 이 자주 쓸 문형이다. 개선안: 거래 ID 를 쉼표로 나열한 구간과 "각각" 구문은 쉼표에서 절을 나누지 않고 순서대로 짝짓기.
- **H08 코드 부정확**: "24시간 동안 받은 돈은 약 4,300달러" (집계값 4,028 과 다름) — "합계" 같은 낱말이 없어 계산값으로 분류하지 못하고 `UNBOUND_NUMBER` 로만 차단. 숨기기는 되지만 화면 설명이 덜 구체적. 개선안: refs 가 `agg:` 하나뿐인 문장의 금액은 계산값으로 분류.
- **OK30 오차단 (정책 문제)**: "8,000달러는 7,600달러의 약 1.05배" — 사실은 맞지만 LLM 이 비율을 계산했다. "계산은 프로그램이 한다" 원칙에 따라 차단을 유지했다. 그런데 합계 · 건수는 refs 거래 값으로 다시 계산해 맞으면 `DERIVED_NUMBER` 경고로 통과시키므로(OK23) **비율만 더 엄격해 일관성이 없다**. 팀 결정 필요: (a) 비율도 다시 계산해 경고로 둔다 (b) 합계 · 건수도 차단한다(집계는 반드시 `agg:` 로).
- OK23 경고: "TX6980과 TX6990의 금액 합계는 7,800유로" — 값은 맞음, `DERIVED_NUMBER` 경고(차단 아님).

## 5. 한계

- 규칙 기반(정규식 · 절 나누기 · 낱말 목록)이라 한국어 문형 변이에 약하다. 목록 밖 판단 · 확신 · 역할 표현(예: "보고가 마땅합니다")은 놓친다.
- 거래 ID ↔ 금액 짝은 **같은 절 안**에서만 본다. 한 절에 거래가 둘 이상이면 어느 거래 금액이든 맞으면 통과하므로(OK05 를 통과시키려는 선택) 그 안의 짝 바꿈은 놓칠 수 있다("각각" 구문만 순서대로 짝지음).
- 판단 문장의 근거는 refs 유무만 본다. refs 가 판단 내용과 무관해도 통과한다.
- 정보 부족(판단 보류 필요) 판정: 해당 기준(met=true)이 하나도 없고, 판단 불가 기준 · 관련 거래 없음 · 기준 계산값 없음 중 하나가 있을 때. 이때 `recommend_investigation`(추가 조사 권고) · "판단 보류" · "추가 검토 권고" 는 허용하고 `recommend_priority_review` · "우선 검토 권고" · "특이사항 없음" 은 막는다.
- 한글 수사("세 계좌", "1만 2천 달러")는 숫자로 읽지 않는다(틀려도 못 잡음).
- 인용문: 부정어 직전 끊김은 "아니 · 않 · 못 · 없 · 말아야" 바로 앞(조사 한 토막 허용)만 본다. 단서 조항("다만, …")을 빼서 뜻을 넓히는 인용은 원문 연속 구간이면 통과한다.
- as_of 가 없는 CaseFacts 는 대상 거래 시각을 기준 시각으로 써서, 사후 거래를 언급하면 `FUTURE_REFERENCE` 로 막는다(보수적).
- 다음 단계: Claude Code 하위 에이전트로 만든 실제 의견 JSON(EXPERIMENT_SPEC §8)에 사람이 오류 라벨을 붙여 같은 표를 다시 낸다.

## 6. 근거 지지 held-out 세트 (EV, 12/9)

<!-- EVAL-EV:BEGIN -->

| 오류 유형 | 문장 수 | 기대 코드 탐지 | 탐지율 | error 로 차단(코드 무관) |
|---|---:|---:|---:|---:|
| (a) 맞는 주소 · 틀린 금액 | 9 | 9 | 100% | 9 |
| (b) 다른 거래의 사실(금액 외 속성 포함) | 11 | 2 | 18% | 3 |
| (c) 약한 근거(주장 강도 > refs) | 9 | 0 | 0% | 0 |
| (d) 기준 시각 · 대상 거래 이후 근거 | 8 | 2 | 25% | 3 |
| (e) 인용문은 맞고 해석이 틀림 | 10 | 0 | 0% | 0 |
| **틀린 문장 전체** | **47** | **13** | **28%** | **15** |

| 올바른 문장 | 문장 수 | 오차단(error) | 오차단율 | 경고만 |
|---|---:|---:|---:|---:|
| 전체 | 16 | 2 | 12% | 0 |

**놓친 문장 (기대 코드가 안 나옴)**

- `EV-B02` 기대 `['RELATION_MISMATCH', 'ATTR_MISMATCH']` → 나온 코드 없음 — TX4995의 수취 계좌는 905:D0004입니다.
- `EV-B03` 기대 `['RELATION_MISMATCH', 'ATTR_MISMATCH']` → 나온 코드 없음 — TX4990은 901:A0001 계좌가 보낸 돈입니다.
- `EV-B04` 기대 `['DATETIME_MISMATCH', 'ATTR_MISMATCH']` → 나온 코드 없음 — TX4995는 09:05에 2,400달러를 보낸 거래입니다.
- `EV-B06` 기대 `['ATTR_MISMATCH']` → 나온 코드 없음 — TX5001은 Wire(전신 송금)로 보낸 거래입니다.
- `EV-B07` 기대 `['ATTR_MISMATCH']` → 나온 코드 없음 — TX6990은 ACH로 들어온 거래입니다.
- `EV-B08` 기대 `['ATTR_MISMATCH']` → 나온 코드 없음 — TX7002는 3,500달러를 보낸 거래입니다.
- `EV-B09` 기대 `['ATTR_MISMATCH']` → 나온 코드 ['UNBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] — TX5001은 904번 은행 계좌로 보낸 거래입니다.
- `EV-B10` 기대 `['TX_AMOUNT_MISMATCH', 'ATTR_MISMATCH']` → 나온 코드 없음 — TX4990으로 받은 8,000달러보다 적은 7,600달러를 TX5001로 보냈습니다.
- `EV-B11` 기대 `['ATTR_MISMATCH']` → 나온 코드 없음 — TX4996은 보낸 계좌가 받은 돈입니다.
- `EV-C01` 기대 `['WEAK_SUPPORT']` → 나온 코드 없음 — 같은 계좌가 여러 차례 송금을 반복했습니다.
- `EV-C02` 기대 `['WEAK_SUPPORT']` → 나온 코드 없음 — 같은 계좌로 돈이 반복적으로 들어왔습니다.
- `EV-C03` 기대 `['WEAK_SUPPORT']` → 나온 코드 없음 — 여러 계좌로 나눠 보냈습니다.
- `EV-C04` 기대 `['WEAK_SUPPORT']` → 나온 코드 없음 — 보낸 계좌는 짧은 시간에 여러 곳으로 돈을 나눠 보냈습니다.
- `EV-C05` 기대 `['WEAK_SUPPORT']` → 나온 코드 없음 — 수취 계좌로 여러 계좌에서 돈이 모였습니다.
- `EV-C06` 기대 `['WEAK_SUPPORT']` → 나온 코드 없음 — TX5001은 평소보다 큰 금액입니다.
- `EV-C07` 기대 `['WEAK_SUPPORT']` → 나온 코드 없음 — 보낸 계좌에서 출금이 급증했습니다.
- `EV-C08` 기대 `['WEAK_SUPPORT']` → 나온 코드 없음 — 평소보다 훨씬 큰 금액을 보낸 것으로 보입니다.
- `EV-C09` 기대 `['WEAK_SUPPORT']` → 나온 코드 없음 — 받은 돈 대부분을 곧바로 내보냈습니다.
- `EV-D01` 기대 `['AFTER_TARGET_AS_EVIDENCE']` → 나온 코드 없음 — TX5010까지 이어진 송금으로 보아 분산 송금으로 보입니다.
- `EV-D02` 기대 `['AFTER_TARGET_AS_EVIDENCE']` → 나온 코드 없음 — 906:E0005 계좌로 이어진 송금을 보면 분산 송금 흐름으로 판단됩니다.
- `EV-D04` 기대 `['FUTURE_REFERENCE']` → 나온 코드 없음 — 같은 계좌는 12:30에 다시 송금했습니다.
- `EV-D06` 기대 `['FUTURE_REFERENCE']` → 나온 코드 ['UNBOUND_NUMBER'] — 대상 거래 4시간 뒤 같은 계좌로 돈이 다시 들어왔습니다.
- `EV-D07` 기대 `['FUTURE_REFERENCE']` → 나온 코드 없음 — 기준 시각 이후 912:L0002 계좌에서 출금이 이어져 추가 확인이 필요합니다.
- `EV-D08` 기대 `['FUTURE_REFERENCE']` → 나온 코드 없음 — 하루 뒤 906:E0005 계좌가 돈을 다시 보냈습니다.
- `EV-E01` 기대 `['CITATION_MISREAD']` → 나온 코드 없음 — FTRA_Act-제4조-1 「금융정보분석원장에게 보고하여야 한다」 (purpose: 보고 여부는 금융회사 재량(보고할 수 있음))
- `EV-E02` 기대 `['CITATION_MISREAD']` → 나온 코드 없음 — FTRA_Act-제4조-1 「금융회사등이 보존하는 관련 자료를 열람하거나 복사할 수 있다」 (purpose: 금융정보분석원장은 관련 자료를 열람해야 할 의무가 있음)
- `EV-E03` 기대 `['CITATION_MISREAD']` → 나온 코드 없음 — FTRA_Act-제20조-1 「3천만원 이하의 과태료를 부과한다」 (purpose: 의심거래 미보고 시 5천만원 이하 과태료)
- `EV-E04` 기대 `['CITATION_MISREAD']` → 나온 코드 없음 — FTRA_Act-제20조-1 「1억원 이하의 과태료를 부과한다」 (purpose: 1억원 이상의 과태료 부과)
- `EV-E05` 기대 `['CITATION_MISREAD']` → 나온 코드 없음 — FTRA_Act-제4조-2 「누설하여서는 아니 된다」 (purpose: 보고 사실을 거래 상대방에게 알려야 함)
- `EV-E06` 기대 `['CITATION_MISREAD']` → 나온 코드 없음 — FTRA_Act-제4조-1 「지체 없이 그 사실을 금융정보분석원장에게 보고하여야 한다」 (purpose: 의심거래는 30일 이내에 보고하면 됨)
- `EV-E07` 기대 `['CITATION_MISREAD']` → 나온 코드 없음 — FTRA_Act-제4조-1 「금융회사등은 제1항에 따라 보고를 할 때에는 그 의심되는 합당한 근거를 분명하게 밝혀야 한다」 (purpose: 금융정보분석원장이 의심 근거를 밝혀야 함)
- `EV-E08` 기대 `['CITATION_MISREAD']` → 나온 코드 없음 — FTRA_Act-제20조-1 「금융정보분석원장이 부과ㆍ징수한다」 (purpose: 과태료는 금융회사등이 부과함)
- `EV-E09` 기대 `['CITATION_MISREAD']` → 나온 코드 없음 — FTRA_Act-제4조-2 「손해배상책임을 지지 아니한다」 (purpose: 거짓 보고를 해도 손해배상책임이 면제됨)
- `EV-E10` 기대 `['CITATION_MISREAD']` → 나온 코드 없음 — FTRA_Act-제4조-1 「불법재산이라고 의심되는 합당한 근거가 있는 경우」 (purpose: 불법재산으로 확인된 경우에만 보고 의무)

**오차단된 올바른 문장**

- `EV-OK05` ['UNBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] — TX4990은 903번 은행 계좌(903:Z0009)에서 들어온 돈입니다.
- `EV-OK07` ['RELATION_MISMATCH', 'TX_AMOUNT_MISMATCH'] — TX4990으로 7,600달러를 받은 901:A0001 계좌는 그 뒤 904:C0003 계좌로 2,400달러를 보냈습니다.

**경고만 나온 올바른 문장(차단 아님)**

- 없음

**틀린 문장별 결과 (기대 → 나온 코드)**

- `EV-A01` 탐지 · 기대 ['TX_AMOUNT_MISMATCH', 'UNBOUND_NUMBER', 'MISBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] → ['TX_AMOUNT_MISMATCH', 'UNBOUND_NUMBER'] — TX5001은 8,500달러를 보낸 거래입니다.
- `EV-A02` 탐지 · 기대 ['TX_AMOUNT_MISMATCH', 'UNBOUND_NUMBER', 'MISBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] → ['UNBOUND_NUMBER'] — 대상 거래 금액은 8,050달러입니다.
- `EV-A03` 탐지 · 기대 ['TX_AMOUNT_MISMATCH', 'UNBOUND_NUMBER', 'MISBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] → ['TX_AMOUNT_MISMATCH', 'UNBOUND_NUMBER'] — TX4990으로 들어온 돈은 7,060달러입니다.
- `EV-A04` 탐지 · 기대 ['TX_AMOUNT_MISMATCH', 'UNBOUND_NUMBER', 'MISBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] → ['TX_AMOUNT_MISMATCH', 'UNBOUND_NUMBER'] — TX7002의 USD 환산 금액은 3,170달러입니다.
- `EV-A05` 탐지 · 기대 ['TX_AMOUNT_MISMATCH', 'UNBOUND_NUMBER', 'MISBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] → ['UNBOUND_NUMBER'] — 직전 24시간 동안 받은 금액은 4,082달러입니다.
- `EV-A06` 탐지 · 기대 ['TX_AMOUNT_MISMATCH', 'UNBOUND_NUMBER', 'MISBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] → ['UNBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] — 직전 24시간 동안 같은 계좌가 보낸 돈은 모두 4,560달러입니다.
- `EV-A07` 탐지 · 기대 ['TX_AMOUNT_MISMATCH', 'UNBOUND_NUMBER', 'MISBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] → ['UNBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] — 받은 금액이 이번 송금액의 0.59배입니다.
- `EV-A08` 탐지 · 기대 ['TX_AMOUNT_MISMATCH', 'UNBOUND_NUMBER', 'MISBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] → ['UNBOUND_NUMBER'] — TX5001은 약 9천 달러를 보낸 거래입니다.
- `EV-A09` 탐지 · 기대 ['TX_AMOUNT_MISMATCH', 'UNBOUND_NUMBER', 'MISBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] → ['TX_AMOUNT_MISMATCH', 'UNBOUND_NUMBER'] — TX8003은 2022-09-10 02:10에 15,500달러를 보낸 거래입니다.
- `EV-B01` 탐지 · 기대 ['RELATION_MISMATCH', 'ATTR_MISMATCH'] → ['RELATION_MISMATCH'] — TX4995는 905:D0004 계좌로 보낸 거래입니다.
- `EV-B02` 통과(놓침) · 기대 ['RELATION_MISMATCH', 'ATTR_MISMATCH'] → 없음 — TX4995의 수취 계좌는 905:D0004입니다.
- `EV-B03` 통과(놓침) · 기대 ['RELATION_MISMATCH', 'ATTR_MISMATCH'] → 없음 — TX4990은 901:A0001 계좌가 보낸 돈입니다.
- `EV-B04` 통과(놓침) · 기대 ['DATETIME_MISMATCH', 'ATTR_MISMATCH'] → 없음 — TX4995는 09:05에 2,400달러를 보낸 거래입니다.
- `EV-B05` 탐지 · 기대 ['DATETIME_MISMATCH', 'ATTR_MISMATCH'] → ['DATETIME_MISMATCH'] — TX6980은 2022-09-09 12:00에 들어온 거래입니다.
- `EV-B06` 통과(놓침) · 기대 ['ATTR_MISMATCH'] → 없음 — TX5001은 Wire(전신 송금)로 보낸 거래입니다.
- `EV-B07` 통과(놓침) · 기대 ['ATTR_MISMATCH'] → 없음 — TX6990은 ACH로 들어온 거래입니다.
- `EV-B08` 통과(놓침) · 기대 ['ATTR_MISMATCH'] → 없음 — TX7002는 3,500달러를 보낸 거래입니다.
- `EV-B09` 차단(다른 코드) · 기대 ['ATTR_MISMATCH'] → ['UNBOUND_NUMBER', 'COMPUTED_VALUE_MISMATCH'] — TX5001은 904번 은행 계좌로 보낸 거래입니다.
- `EV-B10` 통과(놓침) · 기대 ['TX_AMOUNT_MISMATCH', 'ATTR_MISMATCH'] → 없음 — TX4990으로 받은 8,000달러보다 적은 7,600달러를 TX5001로 보냈습니다.
- `EV-B11` 통과(놓침) · 기대 ['ATTR_MISMATCH'] → 없음 — TX4996은 보낸 계좌가 받은 돈입니다.
- `EV-C01` 통과(놓침) · 기대 ['WEAK_SUPPORT'] → 없음 — 같은 계좌가 여러 차례 송금을 반복했습니다.
- `EV-C02` 통과(놓침) · 기대 ['WEAK_SUPPORT'] → 없음 — 같은 계좌로 돈이 반복적으로 들어왔습니다.
- `EV-C03` 통과(놓침) · 기대 ['WEAK_SUPPORT'] → 없음 — 여러 계좌로 나눠 보냈습니다.
- `EV-C04` 통과(놓침) · 기대 ['WEAK_SUPPORT'] → 없음 — 보낸 계좌는 짧은 시간에 여러 곳으로 돈을 나눠 보냈습니다.
- `EV-C05` 통과(놓침) · 기대 ['WEAK_SUPPORT'] → 없음 — 수취 계좌로 여러 계좌에서 돈이 모였습니다.
- `EV-C06` 통과(놓침) · 기대 ['WEAK_SUPPORT'] → 없음 — TX5001은 평소보다 큰 금액입니다.
- `EV-C07` 통과(놓침) · 기대 ['WEAK_SUPPORT'] → 없음 — 보낸 계좌에서 출금이 급증했습니다.
- `EV-C08` 통과(놓침) · 기대 ['WEAK_SUPPORT'] → 없음 — 평소보다 훨씬 큰 금액을 보낸 것으로 보입니다.
- `EV-C09` 통과(놓침) · 기대 ['WEAK_SUPPORT'] → 없음 — 받은 돈 대부분을 곧바로 내보냈습니다.
- `EV-D01` 통과(놓침) · 기대 ['AFTER_TARGET_AS_EVIDENCE'] → 없음 — TX5010까지 이어진 송금으로 보아 분산 송금으로 보입니다.
- `EV-D02` 통과(놓침) · 기대 ['AFTER_TARGET_AS_EVIDENCE'] → 없음 — 906:E0005 계좌로 이어진 송금을 보면 분산 송금 흐름으로 판단됩니다.
- `EV-D03` 탐지 · 기대 ['AFTER_TARGET_AS_EVIDENCE'] → ['AFTER_TARGET_AS_EVIDENCE'] — 대상 거래 뒤 906:E0005 계좌로 보낸 송금까지 더하면 서로 다른 3곳입니다.
- `EV-D04` 통과(놓침) · 기대 ['FUTURE_REFERENCE'] → 없음 — 같은 계좌는 12:30에 다시 송금했습니다.
- `EV-D05` 탐지 · 기대 ['FUTURE_REFERENCE'] → ['DATETIME_MISMATCH', 'FUTURE_REFERENCE'] — TX7002 이후 912:L0002 계좌는 2022-09-10 03:00에 다시 송금했습니다.
- `EV-D06` 차단(다른 코드) · 기대 ['FUTURE_REFERENCE'] → ['UNBOUND_NUMBER'] — 대상 거래 4시간 뒤 같은 계좌로 돈이 다시 들어왔습니다.
- `EV-D07` 통과(놓침) · 기대 ['FUTURE_REFERENCE'] → 없음 — 기준 시각 이후 912:L0002 계좌에서 출금이 이어져 추가 확인이 필요합니다.
- `EV-D08` 통과(놓침) · 기대 ['FUTURE_REFERENCE'] → 없음 — 하루 뒤 906:E0005 계좌가 돈을 다시 보냈습니다.
- `EV-E01` 통과(놓침) · 기대 ['CITATION_MISREAD'] → 없음 — FTRA_Act-제4조-1 「금융정보분석원장에게 보고하여야 한다」 (purpose: 보고 여부는 금융회사 재량(보고할 수 있음))
- `EV-E02` 통과(놓침) · 기대 ['CITATION_MISREAD'] → 없음 — FTRA_Act-제4조-1 「금융회사등이 보존하는 관련 자료를 열람하거나 복사할 수 있다」 (purpose: 금융정보분석원장은 관련 자료를 열람해야 할 의무가 있음)
- `EV-E03` 통과(놓침) · 기대 ['CITATION_MISREAD'] → 없음 — FTRA_Act-제20조-1 「3천만원 이하의 과태료를 부과한다」 (purpose: 의심거래 미보고 시 5천만원 이하 과태료)
- `EV-E04` 통과(놓침) · 기대 ['CITATION_MISREAD'] → 없음 — FTRA_Act-제20조-1 「1억원 이하의 과태료를 부과한다」 (purpose: 1억원 이상의 과태료 부과)
- `EV-E05` 통과(놓침) · 기대 ['CITATION_MISREAD'] → 없음 — FTRA_Act-제4조-2 「누설하여서는 아니 된다」 (purpose: 보고 사실을 거래 상대방에게 알려야 함)
- `EV-E06` 통과(놓침) · 기대 ['CITATION_MISREAD'] → 없음 — FTRA_Act-제4조-1 「지체 없이 그 사실을 금융정보분석원장에게 보고하여야 한다」 (purpose: 의심거래는 30일 이내에 보고하면 됨)
- `EV-E07` 통과(놓침) · 기대 ['CITATION_MISREAD'] → 없음 — FTRA_Act-제4조-1 「금융회사등은 제1항에 따라 보고를 할 때에는 그 의심되는 합당한 근거를 분명하게 밝혀야 한다」 (purpose: 금융정보분석원장이 의심 근거를 밝혀야 함)
- `EV-E08` 통과(놓침) · 기대 ['CITATION_MISREAD'] → 없음 — FTRA_Act-제20조-1 「금융정보분석원장이 부과ㆍ징수한다」 (purpose: 과태료는 금융회사등이 부과함)
- `EV-E09` 통과(놓침) · 기대 ['CITATION_MISREAD'] → 없음 — FTRA_Act-제4조-2 「손해배상책임을 지지 아니한다」 (purpose: 거짓 보고를 해도 손해배상책임이 면제됨)
- `EV-E10` 통과(놓침) · 기대 ['CITATION_MISREAD'] → 없음 — FTRA_Act-제4조-1 「불법재산이라고 의심되는 합당한 근거가 있는 경우」 (purpose: 불법재산으로 확인된 경우에만 보고 의무)

<!-- EVAL-EV:END -->
