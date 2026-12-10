# 실험 기록

실험 하나에 번호 하나(EXP-001, EXP-002 …)를 붙이고 아래 표에 한 줄씩 남깁니다.
PR 본문의 「어떻게 확인했나」에 이 번호를 적어 주세요.

| 번호 | 날짜 | 모델 | 데이터 버전 · 분할 | PR-AUC | Recall@K | 메모 |
|---|---|---|---|---|---|---|
| EXP-15 | 2026-12-09 | RAG 법규 검색: BM25 · bge-m3 · e5-base · RRF · LLM 단독 | laws-10d3c1d66b39 · questions-b9e1cbf7dba9 (final 16) | 해당 없음 | 조각 R@5 bge-m3 14/16 · RRF 12/16 · BM25 8/16 (LLM 단독 조 단위 8/16) | 탐지 지표 아님. [결과](rag/search_final_summary.md) |
