# RAG 검색 평가 설정 (final 평가 전 고정, 2026-12-09)

조장 결정(A안, #06 스레드 1796790223.331019): 이 설정으로 final 질문 16개를 **한 번만** 평가하고, 결과를 본 뒤 설정을 바꾸지 않는다.
설정은 dev 질문 14개로만 골랐다(`search_dev.md`).

## 데이터
| 항목 | 값 |
|---|---|
| 지식베이스 | `laws-10d3c1d66b39` (laws.jsonl, 223조각, 국내 법령 4개) |
| 평가 질문 | `questions-b9e1cbf7dba9` (dev 14 · final 16 · abstain 4) |
| 적중 정의 | 정답 조각 중 하나라도 상위 k개 안에 있으면 적중. MRR은 첫 정답 조각 순위(20위 밖 0) |
| 주의 | dev와 final은 정답 조각 5개를 함께 쓴다(AML_CFT 제77조-1·제78조-1, FTRA_Act 제4조-2, FTRA_Enf 제8조의2-1, FTRA_Rep 제4조-1). final 결과는 처음 보는 질문 문장에 대한 성능이며 처음 보는 조항에 대한 성능은 아니다 |

## 방식
| 방식 | 설정 |
|---|---|
| S02 BM25 | kiwipiepy 0.24.1(모델 0.24.0) 기본 설정 형태소 분석. 품사 앞자리가 NN·NR·NP·VV·VA·XR·SL·SN·SH·MAG인 형태만 남김(조사·어미 제거). 불용어 목록 없음. k1=1.2, b=0.75, idf=log(1+(N−n+0.5)/(n+0.5)). 조각 `text` 전체(법령명·조·제목 포함)를 색인 |
| S03 임베딩 (주) | `BAAI/bge-m3` revision 5617a9f61b028005a4858fdac845db406aefb181. 접두어 없음, 정규화 후 코사인 유사도, CPU |
| S03 임베딩 (비교) | `intfloat/multilingual-e5-base` revision d128750597153bb5987e10b1c3493a34e5a4502a. `query: `/`passage: ` 접두어 |
| S04 하이브리드 (주) | RRF(BM25 + bge-m3). 점수 = Σ 1/(60 + 순위), 가중치 같음(1:1), 각 검색기 상위 50개를 합침 |
| S04 하이브리드 (비교) | RRF(BM25 + e5-base), 같은 설정 |
| S01 LLM 단독 | 프롬프트 `src/whiteeye/rag/prompts/s01_llm_only_v1.md`(s01-v1). Claude Code 하위 에이전트, 도구 사용 금지. 조 단위로 답하므로 조 단위로 채점(`5_eval_llm_only.py`) |
| 검색 건수 | 평가는 상위 20개까지 순위를 보고 R@1/3/5·MRR 계산. 생성 단계에 넘길 개수는 P2에서 정함 |
| S05 재정렬 | 하지 않음(조건부 항목) |

## 실행 환경
Python 3.14.7, sentence-transformers 6.3.0, transformers 5.23.0, torch 2.15.0+cpu, numpy 2.5.2, Windows 11, CPU

## 코드

저장소 브랜치 `exp/EXP-15-rag-search`의 커밋이 기준이다. 아래 해시는 final 평가를 돌린 로컬 파일 값이며, 저장소로 옮길 때 파일 위치·경로만 바꿨다(설정·로직 같음).

### 로컬 파일 (SHA-256 앞 12자리)
| 파일 | 해시 |
|---|---|
| `src/whiteeye/rag/retrieval.py` | d9b5eb7e7219 |
| `src/whiteeye/rag/eval_search.py` | 392f1204dba2 |
| `src/whiteeye/rag/eval_llm_only.py` | ea41fc695df7 |
| `src/whiteeye/rag/prompts/s01_llm_only_v1.md` | 0c82784f3115 |

