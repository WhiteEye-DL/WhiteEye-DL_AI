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
- `validate_opinion(op, facts)` → `Result(ok, issues)`.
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
| `CITATION_UNKNOWN_DOC` · `CITATION_UNKNOWN_ARTICLE` | 등록되지 않은 문서 · 원문 대조 전 조항 |
| `FOREIGN_AS_LEGAL_BASIS` | FFIEC · FATF 등 해외 자료를 국내 법적 근거로 씀 |
| `VERBATIM_NOT_ALLOWED` | 원문 인용이 허용되지 않은 자료(FATF · FFIEC)를 인용 |
| `ASSERTIVE` · `LABEL_LEAK` | 범죄 · 자금세탁 단정 표현, 정답 · 패턴 정보 노출 |
| `ROLE_CONFLICT` | 보고서 작성자 = 검토자 (업무규정 제82조 제2항) |

- 숫자 허용 예외: 심사 기준 문장 안의 그 기준 팀 정의 수치(24시간 · 3곳 · 50% · 5배), 집계 이름에 적힌 기간(`_24h`).
- 심사 기준 수치는 팀이 정한 조건이며 법령 · 감독 기준이 아닙니다. ①~④는 BE `criteria.py`(12/9) 구현값, ⑤는 제안 상태입니다.

## 4. 아직 정할 것

- 이성진: CaseFacts 를 BE 에서 만들 때 필드 이름 · 집계 이름 규칙 (`agg:<이름>_<기간>`)
- 이재혁: 지식베이스 문서 ID · 조항 표기를 `kb_registry.py` 와 맞추기(지금 목록은 원문 대조한 조항만 넣은 임시본)
- 검증 실패 시 화면 처리(숨김 / 경고 표시 / 템플릿 문장으로 대체)

## 5. 테스트

```bash
python -m pytest -q tests/test_review_validator.py   # 합성 사례 16개, 실제 데이터 없이 실행
```
