# AGENTS.md — WhiteEye-DL_AI (AI 실험 저장소)

**공통 지침은 [WhiteEye 공통 명세 `spec/AGENTS.md`](https://github.com/WhiteEye-DL/WhiteEye-DL.github.io/blob/docs/common-spec/spec/AGENTS.md)를 먼저 읽는다** (데이터 · 비밀 · Git · Slack · 승인 규칙은 거기에만 있다).
기준 문서: 공통 명세 저장소(`WhiteEye-DL.github.io`)의 [`spec/DATA_SPEC.md`](https://github.com/WhiteEye-DL/WhiteEye-DL.github.io/blob/docs/common-spec/spec/DATA_SPEC.md) · [`spec/EXPERIMENT_SPEC.md`](https://github.com/WhiteEye-DL/WhiteEye-DL.github.io/blob/docs/common-spec/spec/EXPERIMENT_SPEC.md) · [`spec/INTERFACE_SPEC.md`](https://github.com/WhiteEye-DL/WhiteEye-DL.github.io/blob/docs/common-spec/spec/INTERFACE_SPEC.md) · [`spec/DECISIONS.md`](https://github.com/WhiteEye-DL/WhiteEye-DL.github.io/blob/docs/common-spec/spec/DECISIONS.md). 이 저장소에는 `spec/` 폴더가 없다(명세 PR 병합 뒤 링크의 `docs/common-spec`을 `main`으로 바꾼다). 아래는 이 저장소에만 해당하는 규칙이다.

## 1. 이 저장소의 산출물

- 공통 데이터 파이프라인(`src/whiteeye/data*`), 공통 평가기(`src/whiteeye/evaluate.py`), 누수 점검, 정형 모델 기준선(`src/whiteeye/baselines`)
- GNN 실험(전종문, `notebooks/` · 별도 브랜치), RAG 출력 검증기(`src/whiteeye/review`, 브랜치 `feat/review-validator`)
- 서비스(BE)에 넘기는 점수 파일 형식은 INTERFACE_SPEC §1(BE API v2.1)

## 2. 실험할 때

- 분할은 `configs/baselines.yaml`의 `split_profiles`로만. 기본 `--profile common_v1`.
- 실험 이름은 D01~D08 · I01~I06으로 시작. 결과 `outputs/runs/<data_version>/<profile>/<이름>_s<시드>/`.
- 다른 코드(Colab 등)로 만든 모델은 `scripts/eval_predictions.py`로 채점한다(자체 지표 계산 금지).
- 하이퍼파라미터는 담당자 재량. `configs/baselines.yaml`에 새 항목으로 추가하고 기존 항목 값을 바꾸지 않는다(이전 결과 재현용).

## 3. 명령

```bash
python -m pytest -q
python scripts/check_leakage.py
python scripts/run_baseline.py D03_lgbm_relhist --seeds 42 43 44 --profile common_v1
python scripts/eval_predictions.py preds.parquet --name D07_mega_pna_lite_s42 --note "..."
python scripts/analyze_failures_profile.py --profile common_v1 --runs D01_lgbm_basic D03_lgbm_relhist
```

데이터 경로: `configs/paths.local.yaml`(커밋 금지) 또는 `WHITEEYE_SOURCE_ROOT` · `WHITEEYE_WORK_ROOT` · `WHITEEYE_OUTPUT_ROOT`. 사용법 상세는 `docs/common_data_eval.md`.
