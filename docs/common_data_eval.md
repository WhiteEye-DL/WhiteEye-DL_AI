# 공통 데이터 · 평가 · 기준 모델 사용법 (초안, `feat/common-data-eval`)

> AI(Claude Code) 작성 초안 · 팀 합의 전. 규칙 값은 `configs/*.yaml` 에만 있고, 미합의 항목은 `configs/team_rules.yaml` 에 `status: proposal` 로 표시.
> 데이터 · 전처리 코드는 양대천 로컬 DLProject(12/7)에서 옮겨 왔다(import 경로만 수정, `static_features` 에 `entity_vocab` 인자 추가).

## 0. 설치 · 경로

```bash
pip install -r requirements.txt          # 로컬(CPU) 확인 버전
cp configs/paths.local.example.yaml configs/paths.local.yaml   # source 루트 = 전처리 결과가 있는 data 폴더
python -m pytest -q                      # 합성 데이터 테스트 (2026-12-09 기준 37개)
```

경로 우선순위: 환경변수 `WHITEEYE_SOURCE_ROOT` · `WHITEEYE_WORK_ROOT` · `WHITEEYE_OUTPUT_ROOT` > `configs/paths.local.yaml` > `configs/data.yaml`.
source(raw · interim · processed)는 읽기만 한다. 새 파일은 work(`data/derived/`) · outputs(`outputs/`)에만 쓴다. 둘 다 Git 제외.

## 1. 공통 데이터

```bash
python scripts/prepare_common_data.py     # 원본 검증 → 그룹표 → 평가 프레임 → data_version
python scripts/check_leakage.py           # 실제 데이터 누수 점검 4종 (실패 시 종료 코드 1)
```

| 항목 | 규칙 |
|---|---|
| 거래 ID | `tx_id` = 원본 Trans.csv 데이터 행 순번(0부터) |
| 계좌 ID | 정수화한 은행 ID + `:` + 계좌번호 (계좌번호만으로는 8개가 겹침) |
| 분할 | 일 단위. Train 9/1~6 · Val 9/7~8 · Test 9/9~10 · 꼬리 9/11~ 제외. 조기 종료는 Train 마지막 2일(내부 홀드아웃) |
| 특성 | 거래 시각보다 **엄격히 이전** 거래만(같은 분 제외). 그래프 통계는 전날까지. 환율 · 범주 사전 · 정규화는 Train 만 |
| 그룹 | 패턴 파일 블록 = 그룹. 크기 = 패턴 파일 행 수. Train 에 거래가 없으면 '처음 보는 그룹'. **평가 · 손실 가중에만** 사용 |
| 버전 | `data_version = <dataset>-<원본 해시 8>-<설정 해시 8>` → `data/derived/<ds>/data_manifest.json` |

## 2. 공통 평가기 `whiteeye.evaluate`

```python
from whiteeye.evaluate import evaluate, load_eval_config, to_markdown
rep = evaluate(eval_val_frame, raw_scores, load_eval_config())   # eval_val_frame = data/derived/.../eval_val.parquet
```

- 필수: AP · P@K/R@K(일별 · 전체, K=100/300/500/1000, 기본 500) · F1(Val 최대 임계값) · 목표 재현율 조사량 · 일별 성능
- 보조: 패턴 유형별 재현율 · 그룹 발견율(크기 구간 · 처음 보는 그룹) · 그룹 없는 양성 재현율 · 속성별 FP/FN · 계좌 단위 · 모델 간 미탐 중복 · 시간
- 순위: 원점수 내림차순, 동점은 `tx_id` 오름차순. Test 는 `configs/eval.yaml` 에서 잠겨 있음

## 3. 기준 모델 · 손실 비교

```bash
python scripts/run_baseline.py --all      # configs/baselines.yaml 의 실험 전부 (CPU)
python scripts/analyze_runs.py            # 비교 · 실패 분석 → outputs/runs/<버전>/analysis.md
```

손실: `bce` · `weighted_bce` · `focal`, 표본: 음성 줄이기 · 양성 재표집 · 그룹 크기 가중(그룹 없는 양성 정책 선택) · 라벨 제한 마스크(숨긴 양성은 손실에서 제외, **음성으로 바꾸지 않음**).

## 4. GPU(Colab · Kaggle T4)

```bash
python scripts/make_notebooks.py [--execute]   # notebooks/gpu_0*.ipynb 생성 (--execute: 로컬 CPU 실행 확인)
```

`gpu_00_env_check` → `gpu_01_tabular_dl_smoke` → `gpu_02_snapshot_gnn_smoke` 순서. 체크포인트는 `outputs/checkpoints/`(Drive), 결과 JSON 은 `outputs/gpu_runs/`.
GPU 에서 실제로 돌렸는지는 결과 JSON 의 `device` 로 확인한다. MEGA-PNA-lite 는 기존 코드를 받은 뒤 같은 데이터 · 평가기로 붙인다.

## 5. 서비스 샘플

```bash
python scripts/make_service_sample.py --run lgbm_relhist   # Val 9/7 하루치, 스키마 = whiteeye.service.schema
```

평가 라벨은 `service_sample/eval_only/` 에만 있다. 서비스 파일에 라벨 · 패턴 · 분할 열이 있으면 `validate()` 가 실패시킨다.
