# 실험 기록

실험 하나에 번호 하나(EXP-001, EXP-002 …)를 붙이고 아래 표에 한 줄씩 남깁니다.
PR 본문의 「어떻게 확인했나」에 이 번호를 적어 주세요.

| 번호 | 날짜 | 모델 | 데이터 버전 · 분할 | PR-AUC | Recall@K | 메모 |
|---|---|---|---|---|---|---|
| EXP-15 | 2026-12-09 | RAG 법규 검색: BM25 · bge-m3 · e5-base · RRF · LLM 단독 | laws-10d3c1d66b39 · questions-b9e1cbf7dba9 (final 16) | 해당 없음 | 조각 R@5 bge-m3 14/16 · RRF 12/16 · BM25 8/16 (LLM 단독 조 단위 8/16) | 탐지 지표 아님. [결과](rag/search_final_summary.md) |
| 3ae574ead72a8510 · f20a02554eb48154 | 2026-12-14 | 전체 은행 공동 학습 GAT(4 · 12에폭) · GINe · GINe+GAN(12에폭), 시드 42~44 | HI-Small 학습 9/2~5 · 선택 9/6 · 비교 9/7~8 | 12에폭 평균 AP 001 .52~.53 · 012 .62~.70 · 070 .0013~.0014 | 하루 500건 001 21.7~22/22 · 012 28/28 · 070 1.3/133 | Kaggle 실행 기록 · 코드는 #15. [기록](run_logs/1214_all_bank_graph/README.md) |
| 3ae574ead72a8510 추가 검증 | 2026-12-14 | GINe+GAN 구성 요소 A~D(보정층 · 복제 · GAN) · 조사 순위 변화, 시드 42~44 | 위와 같음 | 보정층 단계만 AP 001 −.003 · 012 +.003, 복제 · GAN 단계 ±.0005 안 | GAN으로 새로 찾은 양성 0건(27조합) | [기록](run_logs/1214_additional_validation/README.md) |
| gat_variants_1215 | 2026-12-15 | GAT 단독 · CGAN+GAT(42) · MEGA식 · SALT식(43 · 44) | HI-Small 학습 9/1~6 · 에폭 선택과 결과 모두 9/7~8(낙관적) | AP 001 .50~.58 · 012 .69~.77 · 070 .0013~.0017 | 하루 500건 001 21~22/22 · 012 28/28 · 070 1~3/133 | SALT 44는 시간 한도로 끊겨 이어 돌림. [기록](run_logs/1215_gat_variants/README.md) |
| 7be87630dc60fc7b · a6ec185fd7bb4ab7 · 16a32882f2c3dcb9 | 2026-12-15 | (탐색) GINe 입력 · 읽기 변형 gated · gated_bins · ports · ego · ports_ego + 같은 코드 LightGBM, 시드 42~44 | 12/14와 같음(학습 9/2~5 · 선택 9/6 · 비교 9/7~8) | GINe 변형 001 .51~.63 · 012 .66~.69, LightGBM 001 .714 · 012 .755 | 하루 500건 001 21~22/22 · 012 27~28/28 · 070 0~3/133 | 기준 GINe보다 나은 변형 없음(gated_bins 001만 +.10). [기록](run_logs/1215_gine_input_variants/README.md) |
