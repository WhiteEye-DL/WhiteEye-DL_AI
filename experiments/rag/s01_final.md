# S01 LLM 단독 vs 검색 (final 질문 16개, 조 단위 채점)

- generator: {"mode": "subagent", "model": "claude-opus-5-5 (Claude Code 하위 에이전트, 부모 모델 상속)", "runtime": "Claude Code 데스크톱 앱 하위 에이전트(general-purpose), 2026-12-09, 도구 사용 금지 지시(도구 호출 0회 확인)", "prompt_version": "s01-v1 (src/whiteeye/rag/prompts/s01_llm_only_v1.md)", "kb_version": "없음(검색 안 씀). 채점은 laws-10d3c1d66b39, questions-b9e1cbf7dba9"}
- LLM에는 질문과 법령 4개의 이름만 주고 조문은 주지 않았다. 하위 에이전트 결과는 개발 시험용이며 서비스 LLM 성능이 아니다
- **적중 정의(조 단위): 정답 조각이 속한 조 중 하나라도 상위 k개 안에 있으면 적중.** 검색 방식도 상위 5개 조각을 조 단위로 바꿔 같은 기준으로 셌다
- dev와 final은 정답 조각 5개를 함께 쓴다. final 결과는 처음 보는 질문 문장에 대한 성능이며, 처음 보는 조항에 대한 성능은 아니다
- LLM이 낸 조항 30개 중 지식베이스에 없는 조항(없는 조·삭제·카지노 조항 등) 0개

| 방식 | R@1 | R@3 | R@5 | MRR@5 |
|---|---:|---:|---:|---:|
| S01 LLM 단독 | 6/16 | 8/16 | 8/16 | 0.438 |
| bm25 | 5/16 | 7/16 | 8/16 | 0.380 |
| emb:bge-m3 | 8/16 | 11/16 | 14/16 | 0.620 |
| emb:multilingual-e5-base | 5/16 | 8/16 | 9/16 | 0.398 |
| rrf(bm25+emb:bge-m3) | 8/16 | 10/16 | 12/16 | 0.577 |
| rrf(bm25+emb:multilingual-e5-base) | 5/16 | 11/16 | 11/16 | 0.469 |

## S01 질문별

| 질문 | 순위 | LLM이 낸 조항 | 정답 조 |
|---|---:|---|---|
| Q01 | - | FTRA_Act 제4조, FTRA_Enf 제7조 | FTRA_Rep 제3조 |
| Q03 | 2 | FTRA_Act 제4조, FTRA_Enf 제7조 | FTRA_Enf 제7조 |
| Q05 | - | FTRA_Enf 제7조, FTRA_Act 제4조 | FTRA_Rep 제12조 |
| Q07 | 1 | FTRA_Act 제4조 | AML_CFT 제77조의2, FTRA_Act 제4조 |
| Q09 | - | FTRA_Act 제5조, FTRA_Enf 제9조 | AML_CFT 제82조 |
| Q11 | - | FTRA_Act 제4조, FTRA_Act 제5조 | AML_CFT 제77조 |
| Q13 | 1 | FTRA_Act 제4조의2, FTRA_Act 제4조, FTRA_Enf 제8조의2 | FTRA_Act 제4조의2, FTRA_Rep 제4조 |
| Q15 | - | FTRA_Act 제4조 | AML_CFT 제78조 |
| Q17 | 2 | FTRA_Act 제4조의2, FTRA_Enf 제8조의2 | FTRA_Enf 제8조의2 |
| Q19 | 1 | FTRA_Act 제4조의2, FTRA_Enf 제8조의6 | FTRA_Act 제4조의2 |
| Q20 | 1 | FTRA_Act 제5조의2, FTRA_Enf 제10조의4 | AML_CFT 제42조, FTRA_Act 제5조의2 |
| Q22 | - | FTRA_Act 제4조, FTRA_Act 제5조의2 | AML_CFT 제44조의2 |
| Q24 | 1 | FTRA_Enf 제10조의5, FTRA_Act 제5조의2 | FTRA_Enf 제10조의5 |
| Q26 | - | FTRA_Act 제5조의2, FTRA_Enf 제10조의4 | AML_CFT 제66조 |
| Q28 | - | FTRA_Act 제5조의3 | AML_CFT 제48조 |
| Q30 | 1 | FTRA_Act 제5조의4, FTRA_Act 제4조 | AML_CFT 제84조, FTRA_Act 제5조의4 |
