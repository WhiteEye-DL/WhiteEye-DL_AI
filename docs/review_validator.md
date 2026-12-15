# 심사 의견 검증기 · 모의 보고서 템플릿 (팀 합의 전 초안)

담당: 양대천(검증기 · 평가 설계). RAG 검색 · 생성은 이재혁, 거래 사실 계산(CaseFacts) · API 는 이성진 담당안 기준입니다.
이 코드는 **RAG 출력을 받아 확인만** 합니다. 검색 · 생성 코드는 넣지 않습니다.

## 1. 왜 필요한가

LLM 이 쓴 심사 의견에 틀린 금액 · 다른 거래의 숫자 · 없는 거래 ID · 없는 조항이 들어가면 담당자가 잘못 판단할 수 있습니다.
화면에 보여 주기 전에 프로그램으로 걸러 냅니다. 숫자가 "입력 어딘가에 있다"만 보는 것이 아니라
**그 숫자가 문장이 가리키는 거래 · 필드의 값인지**까지 봅니다.

## 2. 흐름

```
거래 사실 계산(SQL · Python) ──► CaseFacts ──► RAG(검색 + LLM) ──► 심사 의견 JSON ──► validate_opinion()
                                     │                                                   │
                                     └──────────────► build_report() ◄── 통과한 서술 ──────┘
```

- `CaseFacts` (`src/whiteeye/review/schema.py`): 대상 거래, 관련 거래(직접 · 2단계), 심사 기준 계산값, 집계값.
  정답 라벨 · split · 패턴 ID 를 넣으면 오류가 납니다.
- 심사 의견 JSON: 사실 문장마다 `refs`(값 주소)를 붙입니다. 예: `tx:TX100.amount_paid`, `agg:sender_out_24h_total`, `crit:1.n_receivers`.
- `validate_opinion(op, facts)` → `Result(ok, issues)`. 옛 형식(`opinion`)과 spec §3 형식(`ai_recommendation` · `inferences` · `missing_info`) 모두 받는다.
- `CaseFacts.from_dict(spec JSON)`: spec §2 CaseFacts(`as_of` · `tx_time` · `met: null` · `after_target` · `unknowns` · `amount_usd`)를 읽는다.
- `build_report(facts, narrative, extra_checks, author, reviewer)` → 시행령 제7조 제1항 기재 사항 순서의 모의 보고서와 검증 결과.

## 3. 오류 코드

| 코드 | 뜻 |
|---|---|
| `UNBOUND_NUMBER` | 사례의 어떤 값과도 맞지 않는 숫자 (LLM 이 만든 숫자일 수 있음) |
| `MISBOUND_NUMBER` | 사례에 있는 숫자지만 다른 거래 · 필드의 값 (예: TX101 금액을 TX100 금액으로 씀) |
| `UNKNOWN_TX_ID` · `TX_NOT_LINKED` | 없는 거래 ID / 문장에 나온 거래가 refs 에 연결되지 않음 |
| `DATETIME_MISMATCH` | 날짜 · 시각이 연결된 거래의 시각과 다름 |
| `UNKNOWN_REF` | 없는 값 주소 |
| `CRITERION_NOT_MET` · `CRITERION_UNKNOWN` | 해당하지 않는 심사 기준을 해당한다고 씀 |
| `CITATION_UNKNOWN_DOC` · `CITATION_UNKNOWN_ARTICLE` | 등록되지 않은 문서 · 조각 / 원문 대조 전 조항(임시 목록 사용 시) |
| `CITATION_ARTICLE_MISMATCH` | 인용한 조(`article`)가 조각 ID 의 조와 다름 (`제4조` 조각을 `제4조의2`로 인용 등) |
| `CITATION_QUOTE_MISMATCH` | 인용문(`quote`)이 그 조각 원문에 없음(공백 차이만 허용) |
| `FOREIGN_AS_LEGAL_BASIS` | FFIEC · FATF 등 해외 자료를 국내 법적 근거로 씀 |
| `VERBATIM_NOT_ALLOWED` | 원문 인용이 허용되지 않은 자료(FATF · FFIEC)를 인용 |
| `ASSERTIVE` · `LABEL_LEAK` | 범죄 · 자금세탁 단정 표현, 정답 · 패턴 정보 노출 |
| `ROLE_CONFLICT` | 보고서 작성자 = 검토자 (업무규정 제82조 제2항) |

12/9 추가 코드 (기존 코드는 이름 · 뜻 그대로, 아래는 더 구체적인 원인을 함께 낸다):

| 코드 | 심각도 | 뜻 |
|---|---|---|
| `TX_AMOUNT_MISMATCH` | error | 같은 절의 거래 ID 와 금액 짝이 틀림 (두 거래 금액을 바꿔 씀, refs 에 다른 거래 금액을 넣어 통과시키려 함). "각각" 구문은 순서대로 짝 |
| `COMPUTED_VALUE_MISMATCH` | error | 합계 · 건수 · 비율 · 배수 · 차액이 CaseFacts 값과 다름 (`UNBOUND_NUMBER`/`MISBOUND_NUMBER` 와 함께 나옴, `expected` 에 집계값) |
| `DERIVED_NUMBER` | warning | refs 거래 값으로 다시 계산하면 맞는 합계 · 건수(LLM 이 계산함 — 원칙은 `agg:` 로 받기) |
| `FUTURE_REFERENCE` | error | 기준 시각 이후 거래 · 날짜 · "다음 날" 같은 사건. 기준 시각 = `as_of`(visible_until), **없으면 대상 거래 시각** |
| `AFTER_TARGET_AS_EVIDENCE` | error | 대상 거래 이후 거래(`after_target`)를 심사 기준 · 추론(12/9 추가) 문장의 근거로 씀 (사실 문장에는 허용) |
| `RELATION_MISMATCH` | error | "X 계좌에서 Y 계좌로" 가 그 거래의 보내는 · 받는 계좌와 다름 |
| `UNSUPPORTED_JUDGMENT` | error | 판단 · 권고 문장에 근거 refs 없음(추론 문장 `basis_refs` 빈 목록, refs 없는 사실 문장의 "의심됩니다 · 필요합니다" 등), 또는 권고 전체에 사실 refs · 기준 · 인용이 하나도 없음 |
| `ROLE_CONFUSION` | error | AI 권고를 담당자 결정처럼 씀: "담당자가 … 결정했습니다", "보고되었습니다", 제외 권고, 권고 값에 담당자 결정 값(`priority_report` · `exclude` · "우선 보고 검토" 등) |
| `MUST_ABSTAIN` | error | 정보 부족(해당 기준 0개 + 판단 불가 기준 · 관련 거래 없음 · 기준 없음)인데 우선 검토 권고 · "특이사항 없음" · 확신 표현("명백히" 등). 추가 조사 권고 · 판단 보류는 허용 |
| `CRITERION_UNDETERMINED` | error | `met: null`(판단 불가) 기준을 해당한다고 씀 |
| `CITATION_QUOTE_CUT_NEGATION` | **error** | 인용문이 원문의 부정어(아니 · 않 · 못 · 없) 바로 앞에서 끊김. 예) "누설하여서는 아니 된다" → "누설하여서는". 원문 연속 구간이라 `CITATION_QUOTE_MISMATCH` 는 안 나오지만 뜻이 뒤집히므로 error 로 둠 |
| `CITATION_QUOTE_CUT_NUMBER` | error | 인용문이 숫자 표현 중간에서 시작 · 끝남. 예) "3천만원" → "천만원" |
| `ATTR_MISMATCH` | error | (12/9 EV) 문장 속 결제 방식 · 통화(금액 뒤 낱말) · "N번 은행"(「N 은행」 · 「N은행」도) 이 그 거래 값과 다름. 주어 거래가 없는 절의 은행 번호는 사례 계좌의 은행이거나 CaseFacts `view_bank`(은행 시야, 예: 070)면 통과 — 앞자리 0은 무시(`070` = `70`). 조사 없는 계좌 · "계좌가 보낸/받은" 은 `RELATION_MISMATCH`, refs 에 시각이 없으면 문장에 나온 거래 시각과 대조(`DATETIME_MISMATCH`) |
| `WEAK_SUPPORT` | error | (12/9 EV) "여러 차례 · 반복" 인데 refs 거래 2건 미만 · 건수 값 2 미만, "평소보다 · 급증" 인데 기준선 refs 없음, "급증" 인데 기준 ④ 해당 아님 |
| `CITATION_MISREAD` | error | (12/9 EV) 인용문은 원문과 같지만 `purpose` 해석이 어긋남: 조동사(하여야 한다 · 할 수 있다 · 아니 된다) ↔ 의무 · 재량 · 금지, 인용문에 없는 금액 · 기간, 이하 ↔ 이상. 주체 · 예외 · 요건 해석은 못 봄(`docs/validator_eval.md` §6 사람 채점) |
| `CITATION_IDX_OUT_OF_RANGE` | error | (12/10) 추론 문장 `citation_idx`(D-I8 선택 필드)의 번호가 `citations` 범위(0 ~ 개수−1) 밖. 정수 배열이 아니면 `SCHEMA_TYPE`. 필드가 없으면 검사 안 함 |

- 인용문 대조(`kb_laws.match_quote`): 공백 · 줄바꿈, 가운뎃점(`ㆍ` U+318D · `·` · `・`), 굽은 · 곧은 따옴표, 줄표 차이만 허용한다. 숫자 · 부정어 · 법률 용어가 바뀌면 `CITATION_QUOTE_MISMATCH`(`expected` 에 가장 비슷한 원문 구간).
- 문장 종류: 추가 확인(`additional_checks`) · 부족 정보(`missing_info`)는 spec 상 문자열이라 refs 를 붙일 수 없다 → 사례에 있는 거래 ID · 값이면 통과(없는 거래 ID 는 `UNKNOWN_TX_ID`).
- 거래 ID 인식: "TX100은" 처럼 조사가 붙어도 인식, spec 숫자 ID(`tx:100.*`)와 "TX100" 표기를 대응. 법령 조 · 항 번호("제7조 제1항")와 계좌 ID 안의 숫자는 숫자 대조에서 뺀다.
- 해외 자료 `purpose` 에 "법적 근거 아님" 처럼 부정한 표기는 `FOREIGN_AS_LEGAL_BASIS` 로 잡지 않는다(spec 예시가 걸리던 문제).

### 추적 정보 (화면 · 감사용)

- `Issue`: `code` · `where`(예 `facts[1]`) · `field` · `index` · `message` · `severity` · `expected`(있어야 할 값) · `found`(문장에 쓴 값).
- `Result.to_dict()` → `{ok, issues[...], blocked}` (JSON 직렬화 가능, spec `validation_result` 필드 포함). `blocked` = 숨길 위치 → 원인 error 코드 목록.
- `annotate_opinion(op, res)` → 문장마다 `{where, text, status(ok · warning · blocked), codes, warnings, issues}`. 숨긴 문장도 원인 코드를 남겨 화면이 이유를 보여 줄 수 있다.

- 숫자 허용 예외: 심사 기준 문장 안의 그 기준 팀 정의 수치(24시간 · 3곳 · 50% · 5배), 집계 이름에 적힌 기간(`_24h`).
  12/10 추가: 모든 문장에서 기준 창 길이 `24시간`(뒤에 안 · 이내 · 동안 · 사이 · 창, 또는 앞에 직전 · 최근 · 지난 · 이전 · 전이 있을 때만,
  "24시간 전에" 같은 시점 주장과 "대상 거래 이후 24시간"은 아님. 12/12 추가: 창이 있는 기준 ①②③⑤ 값이 refs 에 있으면
  "24시간 송금처 수 · 입금액 · 받은 금액" 같은 "24시간 + 집계 명사"도 허용), ④ 가 `met: null` 인 사례의 "3건 미만"(D-D3 `min_prior_sends`).
- 심사 기준 수치는 팀이 정한 조건이며 법령 · 감독 기준이 아닙니다. ①~④는 BE `criteria.py`(12/9) 구현값, ⑤는 D-D2 확정(12/10).
  ④ 비교 통화(USD · 보낸 통화)는 팀 논의 중이라 검증기는 BE 가 준 `met` · `values` 를 그대로 씁니다.

### 12/10 알려진 문제 수정 (PR #6 리뷰 · PR #8 이후 오차단, 재현 테스트 `tests/test_validator_known_issues.py`)

- 부정어 앞 절단: `하여서는 아니 된다` · `할 수 없다` 앞에서 끊긴 인용(예 "…다른 사람에게 누설")도 `CITATION_QUOTE_CUT_NEGATION`.
- 인용문 전체를 따옴표(“…” · "…" · ‘…’)로 감싸면 바깥 한 쌍을 떼고 대조.
- 거래 ID 바로 뒤 괄호 안 금액("TX100(ACH, 12,500 달러)")은 그 거래 금액과 대조(괄호 안 쉼표로 옆 거래와 짝짓던 문제).
- "급증 · 평소보다" 기준선 refs: `crit:4.*` 중 이름에 median · ratio · avg · mean · multiple · baseline 이 든 값도 인정
  (BE `prior_median_paid` · `paid_to_median_ratio`). 기준선 refs 가 없으면 그대로 `WEAK_SUPPORT`.
- 아직 남은 것: 괄호 없는 쉼표 나열(H01) · 한 절에 거래 여럿인 금액 짝, 기준 이름 "금액 급증"이 든 부정문
  ("…기준 ④에 해당하지 않습니다", ④ met=false)의 `WEAK_SUPPORT`, D-D3 "같은 분 제외"(대상과 같은 분 거래를 근거로 써도 통과),
  `missing_info` 에 refs 를 붙이는 스키마 변경. 이 수정 뒤 독립 평가는 하지 않았다(EV2 는 개발에 쓰지 않음, 새 독립 세트 필요).

### 12/12 PR #10 리뷰 반영 (이재혁 12/11)

- "TX200의 24시간 송금처 수는 1곳"(refs `crit:1.n_receivers`) 오차단 해결. refs 에 창이 있는 기준 값이 없거나(거래 값 · ④ 만),
  집계 명사가 아니면("24시간 송금이 이어졌습니다") 그대로 막는다. 건수 · 금액은 전처럼 refs 값과 대조한다.
- 같은 예외가 통과시키던 "대상 거래 이후 24시간 동안" · "이전 24시간 전에" · "24시간 내내" 는 다시 막는다(추가 확인 문장의 "이후 24시간" 은 허용).
- 부정어 앞 절단에 `되지` · `될수` · `을수` 추가("신고가 수리" + 되지 아니한, "식별" + 될 수 없도록, "받" + 을 수 없다).
- 남은 문제(고치지 않음)
  - 급증을 부정한 문장의 `WEAK_SUPPORT`: "TX100 금액은 이전 송금 중앙값과 비교해 크게 늘지 않아 금액 급증 기준에는 해당하지 않는 것으로
    보입니다"(refs `crit:4.paid_to_median_ratio` · `prior_median_paid`, ④ met=false). 위 "금액 급증이 든 부정문" 과 같은 갈래.
  - 「…」 · 『…』 로 감싼 인용, `“…”.` 처럼 닫는 따옴표 뒤에 마침표가 붙은 인용은 `CITATION_QUOTE_MISMATCH`.
  - ④ 판단 불가 설명의 "기준 건수 3건에 못 미쳐" · "3회 미만" 은 `UNBOUND_NUMBER`("3건 미만" 만 허용).
  - 명사 + 조사 + "없" 에서 조사 앞까지만 인용("정당한 사유" + 가 없으면)은 절단으로 잡지 못한다. 조사까지 인용하면 잡힌다.
  - refs 에 `agg:…_24h…` 가 있으면 24 는 이름에 적힌 기간으로 허용되어 "24시간 전에" 도 통과한다(12/9 부터 있던 동작).

## 3-1. 지식베이스 조각 ID 로 인용 (12/9, 이재혁 `laws.jsonl` 기준)

- 국내 법령 인용은 `doc_id` 에 지식베이스 조각 ID 를 쓴다: `<법령코드>-제N조[의M]-<조각번호>`, 예) `FTRA_Rep-제3조-1`.
  법령코드 `FTRA_Act` 특금법 · `FTRA_Enf` 시행령 · `FTRA_Rep` 보고 및 감독규정 · `AML_CFT` 업무규정.
- `article` 은 선택(쓰면 조각의 조와 같아야 함, `제4조제1항`처럼 항 · 호를 붙이는 것은 허용). `quote` 는 그 조각 원문의 연속 구간이어야 한다.
- 법령명 · 법령 번호 · 시행일 · 조 제목은 LLM 이 쓰지 않고 `laws.jsonl` 에서 가져와 화면 · 보고서에 표시한다.
- 해외 자료(FFIEC · FATF)는 지식베이스 밖이라 `kb_registry.py` 목록 그대로(법적 근거 금지 · 원문 인용 금지).
- 사용: `laws = load_laws(path)` → `validate_opinion(op, facts, laws=laws)`. `laws` 를 주면 옛 표기(`특금법` + 조항)는 `CITATION_UNKNOWN_DOC`.
- `generator.kb_version` = `kb_version(path)` → `laws-<SHA-256 앞 12자리>`.
- 지식베이스 · 평가 질문 점검: `python scripts/check_rag_kb.py --laws <laws.jsonl> --questions <test_questions.jsonl> --law-text-dir <법령 원문 txt 폴더>`
  (조각 개수 · 필수 칸 · ID 중복 · 형식, Q01~Q30 · N01~N04, gold 존재, evidence 가 조각 · 법령 원문에 있는지, 검증기 인용 통과)

## 3-2. 평가 · 보고서 채점

- 적대적 평가 세트 · 결과: `docs/validator_eval.md` (`python scripts/eval_validator.py`)
- 모의 보고서 초안 비교 설계 · 채점 함수: `docs/report_draft_study.md`, `report_eval.score_report_draft(draft, facts, laws)`

## 4. 아직 정할 것

- 이성진: CaseFacts 를 BE 에서 만들 때 필드 이름 · 집계 이름 규칙 (`agg:<이름>_<기간>`)
- ~~이재혁: 지식베이스 문서 ID · 조항 표기 맞추기~~ → 12/9 `laws.jsonl` 조각 ID 로 맞춤(§3-1)
- 검증 실패 시 화면 처리(숨김 / 경고 표시 / 템플릿 문장으로 대체) — `blocked` · `annotate_opinion` 으로 원인 코드는 넘겨줄 수 있음
- LLM 이 계산한 값: 합계 · 건수는 다시 계산해 맞으면 경고, 비율은 차단 → 둘 중 하나로 맞추기(`docs/validator_eval.md` §4)

## 5. 테스트

```bash
python -m pytest -q tests   # 12/12 기준 전체 172개(검증기 외 포함), 합성 사례 · 공개 법령 발췌만 사용, 실제 데이터 · LLM 호출 없음
```
