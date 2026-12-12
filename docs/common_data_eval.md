# 공통 데이터 · 평가기 · 기준 모델 사용법 (초안, `feat/common-data-eval`)

> AI(Claude Code)가 쓴 초안이며 팀 합의 전입니다. **공식 평가 규칙이 아닙니다.** 규칙 값은 `configs/*.yaml`에만 있고, 합의되지 않은 항목은 `configs/team_rules.yaml`에 `status: proposal`로 표시돼 있습니다.
> 데이터와 전처리 코드는 양대천의 로컬 DLProject(12/7)에서 옮겨 왔습니다. import 경로만 고쳤고, `static_features`에 `entity_vocab` 인자를 추가했습니다.

## 0. 5분 시작

```bash
git clone -b feat/common-data-eval https://github.com/WhiteEye-DL/WhiteEye-DL_AI.git
cd WhiteEye-DL_AI
python -m venv .venv && .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                                    # 합성 데이터 테스트. 데이터 없이 통과해야 정상
cp configs/paths.local.example.yaml configs/paths.local.yaml   # 데이터 위치 지정 (아래 1절)
```

| 하고 싶은 것 | 명령 | 결과 위치 |
|---|---|---|
| 공통 데이터 준비 | `python scripts/prepare_common_data.py` | `data/derived/HI-Small/` |
| 누수 점검 | `python scripts/check_leakage.py` | `outputs/checks/leakage_<버전>.json` |
| 기준 모델 실행 | `python scripts/run_baseline.py lgbm_relhist_n400 --seeds 42 43 44` | `outputs/runs/<버전>/<실험>_s<시드>/` |
| 실험 비교표 | `python scripts/analyze_runs.py` | `outputs/runs/<버전>/analysis.md` |
| 실패 원인 분석 | `python scripts/diagnose_failures.py [--skip-es]` | `outputs/runs/<버전>/diagnosis.md` |
| 내 모델 점수 평가 | `python scripts/eval_predictions.py preds.parquet --name D07_xxx_s42` (3절) | `outputs/runs/<버전>/<프로필>/<이름>/` |
| GPU 노트북 | Colab에서 `notebooks/gpu_00~02` 열기 (5절) | Drive `WhiteEye/outputs/` |

> **적합 범위 변경 뒤 주의**: 지금 공유 중인 `HI-Small-892825fe-bdbf752d`는 환율 · 범주 사전을 옛 범위(9/1~6)로 구한 데이터입니다. 이 데이터로 누수 점검을 돌리면 3번 항목(`3_train_only_statistics`)이 실패로 나옵니다(환율 최대 0.08% 차이, 9/1에만 있는 `Reinvestment`가 사전에 포함). 다시 만들면 `Reinvestment` 코드는 -1, `Wire` 코드는 6 → 5로 바뀌는데 적합 날짜는 `configs/data.yaml`에 없어 `data_version`은 그대로입니다. **재생성할 때는 버전을 구분할 방법을 먼저 정해야 합니다**(기존 점수 · 모델과 섞이지 않게).

`data/`(원본 제외 폴더만)와 `outputs/`는 Git에 올라가지 않습니다. 원본 · 전처리 데이터와 인증 정보는 커밋하지 않습니다.

## 1. 데이터 준비

### 1-1. 필요한 파일

source 루트에는 원본(raw)과 전처리 결과(interim, processed)가 있습니다. 이 루트는 **읽기만** 합니다.

```text
<source>/raw/ibm_amlworld/   HI-Small_Trans.csv · HI-Small_Patterns.txt · HI-Small_accounts.csv   (약 1.2GB, LI-Small 포함 시)
<source>/interim/            HI-Small_trans.parquet · HI-Small_accounts.parquet · HI-Small_pattern_tx.parquet  (약 134MB)
<source>/processed/HI-Small/ base.parquet · nodes.parquet · meta.json · env_A/ (labels · f_*.parquet)   (약 780MB)
```

- 원본 CSV는 Kaggle의 IBM AMLworld에서 받습니다.
- 팀 공유(12/9, 안): 공유 드라이브 `[1조] > 데이터 및 기타자료 > WhiteEye_data_HI-Small-892825fe-bdbf752d/`
  (`processed/` · `derived/` · `service_sample_val0907/` · `SHA256SUMS.txt` · `README.md`, 약 790MB).
  받은 뒤 그 폴더에서 `sha256sum -c SHA256SUMS.txt`로 확인하고, `WHITEEYE_SOURCE_ROOT`와 `WHITEEYE_WORK_ROOT`를 둘 다 그 폴더로 둡니다.
  라벨이 든 `processed/` · `derived/`는 학습 · 평가 전용이고, 서비스 쪽은 라벨 없는 `service_sample_val0907/`만 씁니다.
- 이미 전처리된 `processed`가 있으면 그대로 읽고 **다시 만들지 않습니다.** 현재 검증된 경로입니다.
- 없으면 `python scripts/prepare_common_data.py --build`를 실행합니다. 같은 코드로 work 루트에 새로 만듭니다.
  - **실제 데이터로 끝까지 돌려 보지는 않았습니다.** 메모리 6GB 이상, 디스크 5GB 이상을 먼저 확인합니다.

### 1-2. 경로 지정 (우선순위 순)

1. 환경변수: `WHITEEYE_SOURCE_ROOT` · `WHITEEYE_WORK_ROOT` · `WHITEEYE_OUTPUT_ROOT`
2. `configs/paths.local.yaml` (Git 제외)
3. `configs/data.yaml` 기본값: 저장소 안의 `data/`, `outputs/`

새 파일은 work 루트(`data/derived/`)와 outputs 루트(`outputs/`)에만 씁니다.

### 1-3. 공통 규칙 (초안)

| 항목 | 규칙 |
|---|---|
| 거래 ID | `tx_id` = 원본 Trans.csv의 데이터 행 순번(0부터) |
| 계좌 ID | 정수화한 은행 ID + `:` + 계좌번호. 계좌번호만으로는 8개가 겹칩니다 |
| 분할 | 일 단위입니다. Train 9/1~6, Val 9/7~8, Test 9/9~10이고, 9/11 이후 꼬리는 뺍니다. Train 안의 학습 · 내부 검증 날짜는 **분할 프로필**(2절)로 정합니다. 추천안 `common_v1`: 9/1 은 이력 계산에만, 학습 9/2~5, 내부 검증(조기 종료) 9/6, 음성 전체 |
| 특성 | 거래 시각보다 **엄격히 이전**인 거래만 씁니다(같은 분 제외). 그래프 통계는 전날까지만 씁니다. 환율 · 범주 사전 · 정규화는 학습일(common_v1: 9/2~5, `day` 1~4)에서만 구합니다(코드 기준, 공유 데이터 재생성 전까지 기존 `meta.json`은 옛 Train 9/1~6 적합) |
| 그룹 | 패턴 파일의 블록 하나가 그룹 하나입니다. Train에 거래가 없는 그룹은 '처음 보는 그룹'입니다. 그룹 정보는 **평가와 손실 가중에만** 쓰고 특성에는 넣지 않습니다 |
| 버전 | `data_version = <dataset>-<원본 해시 8>-<설정 해시 8>`. 현재 값은 `HI-Small-892825fe-bdbf752d`입니다. `configs/data.yaml` 숫자를 바꾸면 버전도 바뀝니다 |

## 2. 기준 모델 실험 설정과 결과 저장

- 실험 정의는 `configs/baselines.yaml`의 `experiments:` 아래 한 줄입니다.
  - 모델은 `lgbm` · `mlp` · `resmlp`, 특성 묶음은 `basic` · `hist` · `relhist`입니다.

    | 묶음 | 열 수 | 구성 (모두 거래 시각보다 엄격히 이전 거래로 계산) |
    |---|---|---|
    | `basic` | 13 | 금액(log) · 정수 금액 · 통화 일치 · 같은 은행 · 자기 이체 · 시 · 요일 · 지급방식 · 통화 코드 · 계좌 법인 유형 |
    | `hist` | 53 | basic + 송 · 수신 계좌 이력 40개(누적 · 60분 · 24시간 · 7일 건수 · 금액, 마지막 거래 후 경과, 계좌 나이, 신규 여부, 평소 대비 금액) |
    | `relhist` | 76 | hist + 관계 23개(거래상대 고유 수 `*_uniq`, 거래쌍 반복 · 역방향 `pair_*`, 전날까지 그래프 `snap_*`: 차수 · 가중 · 연결 요소 · 상호성 · 이웃 차수 · PageRank) |
  - 손실은 `bce` · `weighted_bce` · `focal`입니다.
  - 그 밖의 옵션:

    | 옵션 | 뜻 |
    |---|---|
    | `pos_resample` | 양성 재표집 배수 |
    | `group_weight_power` + `ungrouped_policy` | 그룹 크기 가중 |
    | `label_known_frac` | 라벨 제한 마스크. 숨긴 양성은 손실에서 빼고 음성으로 바꾸지 않습니다 |
    | `params` | 모델 설정 덮어쓰기 |
    | `train_frac` | 학습량 축소 |
    | `input: catmiss` | MLP 입력에 범주 one-hot과 결측 표시를 추가 |
    | `impute` | LightGBM에 MLP와 같은 전처리를 적용 |
- 분할 프로필(`configs/baselines.yaml`의 `split_profiles`, 실행할 때 `--profile <이름>`):

  | 프로필 | 학습 | 내부 검증(조기 종료) | 음성 | 용도 |
  |---|---|---|---|---|
  | (없음) | 9/1~4 | 9/5~6 | 0.2 | 12/9 새벽 예비 실험 재현용 |
  | `common_v1` | 9/2~5 | 9/6 | 전체 | **공통 조건 추천안**(팀 합의 전). 9/1 은 이력 계산에만 |
  | `days_only` · `neg_only` | | | | 통제 실험용(날짜만 / 음성만 바꿈) |

  프로필을 주면 결과는 `outputs/runs/<버전>/<프로필>/` 에 따로 쌓입니다(비교는 같은 프로필끼리만).
- 음성 표본화는 tx_id 해시라서 재현됩니다.
- 평가: Val 전체를 씁니다. **`run_baseline.py`는 Test를 읽지 않습니다**(`configs/eval.yaml`에서 Test가 잠겨 있습니다).
- 시드: `--seeds 42 43 44`로 모델 시드만 바꿉니다. 결과 이름 끝에 `_s<시드>`가 붙습니다.
- D 번호 실험(내부기획서 v0.5): `python scripts/run_baseline.py D01_lgbm_basic D02_lgbm_hist D03_lgbm_relhist D04_mlp_basic D05_mlp_relhist D06_resmlp_relhist --seeds 42 43 44 --profile common_v1`
- LightGBM D01~D03 설정은 이재혁 12/8 설정(leaves 31 · min_child 100 · L2 10 · 최대 600회 · 조기 종료 80)입니다.
  음성 전체를 쓸 때 정규화가 없으면(L2 0) 1회째에서 내부 검증 AP 가 가장 높게 나와 학습이 사실상 멈춥니다(12/9 통제 실험).
- 실험 하나의 결과 폴더(`outputs/runs/<data_version>/<실험>/`):

  ```text
  config.json      설정 · 시드 · 데이터 버전 · 특성 목록 · 분할 크기 · 플랫폼
  metrics.json     평가기 전체 출력 + 학습 정보(반복 수 · 에폭 기록 · 중요 특성)
  report.md        사람이 읽는 요약 + 학습 로그
  pred_val.parquet tx_id · 원점수 (다른 분석에 재사용)
  ```

- `outputs/runs/<data_version>/summary.csv`에 실험마다 한 줄씩 추가됩니다. 같은 이름으로 다시 돌리면 그 줄을 덮어씁니다.
- 실험 번호(EXP-)와 실험 기록표 연결은 팀 규칙이 정해지면 붙입니다. 지금은 `summary.csv`의 실험 이름이 기준입니다.
- 실험 도중 오류가 나면 `<실험>/FAILED.txt`에 기록하고 다음 실험으로 넘어갑니다.

## 3. 공통 평가기 `whiteeye.evaluate`로 내 모델 평가하기

다른 코드로 학습한 모델도 Val의 `tx_id`별 점수만 있으면 같은 기준으로 잴 수 있습니다.

```bash
python scripts/eval_predictions.py preds.parquet --name D07_mega_pna_lite_s42 --profile common_v1 --note "T4, 12 epoch"
```

- 예측 파일: `tx_id`(원본 CSV 데이터 행 순번, 0부터) · `score`(원점수, 클수록 위험). Val 965,524건이 빠짐 · 중복 없이 있어야 합니다. Test 는 받지 않습니다.
- 그래프 모델은 이웃 · 특성을 **그 거래 시각 이전**(또는 전날까지 스냅샷)으로만 만들어야 같은 조건입니다.

파이썬에서 직접 쓰려면:

```python
import polars as pl
from whiteeye.evaluate import EvalConfig, evaluate, to_markdown
from whiteeye.utils import load_config

ev = pl.read_parquet("data/derived/HI-Small/eval_val.parquet")         # tx_id · day · 라벨 · 그룹 · 지급방식 …
scores = my_scores_aligned_to(ev["tx_id"])                              # 원점수(클수록 위험), ev 행 순서와 같게
rep = evaluate(ev, scores, EvalConfig.from_yaml(load_config("eval")))
print(to_markdown(rep, "내 모델 (Val)"))
```

- 필수 지표:
  - AP
  - P@K와 R@K: 일별과 전체 둘 다. K는 100 · 300 · 500 · 1000이고 기본값은 일별 500
  - F1: Val에서 최대가 되는 임계값 기준이라 참고용
  - 목표 재현율을 채우는 데 필요한 검토 건수
  - 일별 성능
- 보조 지표:
  - 패턴 유형별 재현율
  - 그룹 발견율(크기 구간별 · 처음 보는 그룹)
  - 그룹 없는 양성의 재현율
  - 속성별 FP/FN
  - 계좌 단위 지표
  - 모델 간 미탐 중복(`miss_overlap`)
  - 시간
- 순위: 원점수 내림차순으로 매기고, 동점이면 `tx_id` 오름차순입니다. 확률로 바꾸지 않은 점수를 그대로 넣습니다.

## 4. 결과 읽는 법 (12/9 현재, 참고용)

- 기준선 비교표는 `outputs/runs/<버전>/analysis.md`에 있습니다.
- 원인 분석은 `diagnosis.md`에 있습니다. 해석은 연구 문서 `docs/02_research/연구가설_검증_및_실험계획_v0.3.md`의 부록에 적었습니다.
- **튜닝하지 않은 CPU 소규모 실행**입니다. 모델 선택이나 최종 성능 근거로 쓰지 않습니다.

## 5. GPU (Colab · Kaggle T4)

1. Colab에서 `파일 → 노트북 열기 → GitHub`을 엽니다.
   - 주소 `https://github.com/WhiteEye-DL/WhiteEye-DL_AI/blob/feat/common-data-eval/notebooks/gpu_00_env_check.ipynb`를 넣습니다.
   - 또는 `https://colab.research.google.com/github/WhiteEye-DL/WhiteEye-DL_AI/blob/feat/common-data-eval/notebooks/gpu_00_env_check.ipynb`로 바로 엽니다.
2. `런타임 → 런타임 유형 변경 → T4 GPU`를 고른 뒤 `모두 실행`합니다. 첫 셀이 브랜치를 clone하고 `requirements-gpu.txt`를 설치합니다.
   - torch · numpy 등은 Colab에 깔린 것을 그대로 씁니다.
3. 순서는 `gpu_00_env_check` → `gpu_01_tabular_dl_smoke` → `gpu_02_snapshot_gnn_smoke`입니다.
4. 첫 셀 맨 위의 `WHITEEYE_SMOKE` 값으로 데이터를 고릅니다.

   | 값 | 데이터 | Drive |
   |---|---|---|
   | `"1"` (기본) | 합성 데이터 | 연결 안 함. 결과는 `/content/outputs`에 저장되며 세션이 끝나면 사라짐 |
   | `"0"` | 실제 Train/Val | 연결함 |

   `"0"`으로 쓰려면 먼저 Drive에 `MyDrive/WhiteEye/data/`를 만들고 1-1절의 `processed/`를 올려 둡니다.
   - 결과와 체크포인트는 `MyDrive/WhiteEye/outputs/{gpu_runs, checkpoints}`에 저장되므로 세션이 끊겨도 이어서 학습합니다.
5. 결과 JSON의 `device`가 `cuda`일 때만 GPU에서 실행한 것으로 기록합니다.
   - 2026-12-09 Colab T4(CUDA 13.0, torch 2.14.1, Python 3.13)에서 스모크 3개 모두 `device=cuda`로 통과했습니다. 버전 불일치는 0건이었습니다.
   - 이 실행에서 GPU 체크포인트 재개 오류를 하나 찾아 고쳤습니다(커밋 e120e1a).
   - 실제 Train/Val 데이터(`WHITEEYE_SMOKE="0"`)로는 아직 돌려 보지 않았습니다.
6. Kaggle은 데이터셋을 `/kaggle/input/whiteeye-data`에 붙이면 같은 노트북이 동작합니다. Kaggle에서는 아직 확인하지 않았습니다.
7. MEGA-PNA-lite는 기존 코드(전종문 담당)를 받은 뒤 같은 데이터와 평가기로 붙입니다. 재구현하지 않습니다.

노트북을 고쳤다면 `python scripts/make_notebooks.py [--execute]`로 다시 만듭니다. `--execute`는 로컬 CPU에서 오류가 없는지만 확인합니다.

## 6. 서비스 샘플

```bash
python scripts/make_service_sample.py --run lgbm_relhist   # Val 9/7 하루치, 스키마 = whiteeye.service.schema
```

평가 라벨은 `service_sample/eval_only/`에만 있습니다. 서비스 파일에 라벨 · 패턴 · 분할 열이 있으면 `validate()`가 실패시킵니다.
