# 심사 도우미 RAG — 법규 검색 (EXP-15)

질문에 맞는 국내 AML 법규 조항을 찾는 검색기와 평가 코드다. 위험점수와 심사 순서는 바꾸지 않는다.

## 데이터 (커밋하지 않음)
- `data/processed/rag/laws.jsonl` — 법규 4개(특금법·시행령·보고 및 감독규정·자금세탁방지 업무규정)를 조항별로 나눈 223조각 (`laws-10d3c1d66b39`)
- `data/processed/rag/test_questions.jsonl` — 평가 질문 34개, `split`: dev 14 · final 16 · abstain 4 (`questions-b9e1cbf7dba9`)
- 파일은 슬랙 #05·#06 RAG 스레드 첨부본을 쓴다. 법규 원문(`data/raw/laws/*.doc`)은 국가법령정보센터에서 받는다.

## 실행 순서
| 순서 | 파일 | 하는 일 |
|---|---|---|
| 1 | `split_laws.py` | 법규 원문 → `laws.jsonl` (카지노 전용·삭제·시행 전 조항 제외) |
| 2 | `make_questions.py` | 질문·정답 조각·근거 문구 → `test_questions.jsonl` |
| 3 | `check_data.py` | id 형식·필수 칸·중복·정답 연결·근거 문구 점검 |
| 4 | `eval_search.py [--final]` | BM25 · 임베딩 · RRF 하이브리드 평가 → `experiments/rag/search_<split>.md` |
| 5 | `eval_llm_only.py [--final]` | 검색 없는 LLM 단독(S01) 채점. 하위 에이전트 출력 `experiments/rag/s01_<split>_raw.json` 필요 |
| 6 | `eval_all_gold.py` | 보조 지표 all-gold@5(정답 조각 2개 이상인 질문에서 모두 찾았는지). 4번 결과 jsonl만 읽음 → `experiments/rag/all_gold.md` |

- 검색기(`retrieval.py`)는 모두 `search(질문, k) -> [(조각 id, 점수)]` 형태다. 조각 id는 공통 스키마의 `doc_id`와 같다.
- **final은 설정을 고정한 뒤 한 번만 쓴다.** 설정은 `experiments/rag/search_config.md`.
- 필요 패키지: `kiwipiepy`, `sentence-transformers` (버전은 `requirements.txt`에 고정) (임베딩 모델은 처음 실행 때 Hugging Face에서 받는다. bge-m3 약 2.3GB, e5-base 약 1.1GB)
