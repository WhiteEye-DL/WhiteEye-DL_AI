# 은행별 거래 관측 범위에서의 탐지 모델 재현

IBM AMLworld HI-Small의 전체 은행 학습 거래를 사용해 하나의 모델을 학습합니다. 각 거래를 분류할 때는 평가 대상 은행이 관측하는 거래와 과거 이웃을 사용합니다. 은행 번호는 원본 문자열로 다룹니다.

| 실행 | 학습 | 모델 선택 및 F1 임계값 | 평가 및 해석 |
| --- | --- | --- | --- |
| 논문 날짜 기준 팀 비교 | 9/1~6 | 9/7~8 | 평가 전에 정한 은행 24곳, 9/9~18과 9/9~10 별도 |
| GAN 보정 및 LightGBM 입력 대조 | 9/1~6 | 9/7~8 | 공개된 평가 구간의 사후 탐색. 평가 결과 후 고른 5곳은 사례 분석 |
| 초기 12에폭 구성 요소 대조 | 9/2~5 | 9/6 | 9/7~8 개발 비교. 위 표의 수치와 합산하지 않는다 |

## 환경과 입력

- Linux 또는 Colab, 딥러닝 학습은 Tesla T4. LightGBM은 CPU에서 실행합니다.
- 저장소 루트에서 공통 평가기와 실험 의존성을 설치합니다. 팀 실행 환경은 Python 3.13, Torch 2.14.1, PyG 2.8.1, Polars 1.36.1, LightGBM 4.6.0이었습니다. 후속 고정 트리 대조는 LightGBM 4.7.0에서 실행했습니다.
- `INPUTS`에 `HI-Small_Trans.csv`, `eval_train.parquet`, `eval_val.parquet`가 필요합니다. 팀 입력과 체크포인트는 팀 Drive에서 받습니다. 출력·캐시에는 저장소 밖 경로를 사용합니다.
- `--output`을 보존하면 같은 명령으로 완료된 모델을 건너뛰고 남은 학습을 재개합니다. 같은 출력 경로를 두 런타임에 동시에 연결하면 체크포인트가 덮일 수 있습니다.

```bash
python -m pip install -e .
python -m pip install -r experiments/detection_reproduction/requirements.txt
cd experiments/detection_reproduction
INPUTS=/path/to/inputs
OUT=/path/to/paper_split
LOCAL=/path/to/local_cache
```

## 학습과 체크포인트

팀 학습은 시드 42·43·44를 사용했습니다. 그래프 모델은 최대 20에폭, LightGBM은 최대 1,000트리입니다. 에폭별 학습·검증 손실, AP, F1과 가중치를 남기고, 검증 AP로 best를 고릅니다. LightGBM의 가중치는 20트리 간격으로 저장합니다.

```bash
python run_paper_split.py --inputs "$INPUTS" --output "$OUT" --work "$LOCAL" \
  --seeds 42 43 44 --models lightgbm gat gine gine_gan
```

Colab에서 팀이 사용한 빠른 이웃 표본화는 `colab/fast_run.py`에 있습니다. 시작할 때 표본화 결과를 원래 코드와 대조합니다.

```bash
python -u colab/fast_run.py --raw "$INPUTS/HI-Small_Trans.csv" \
  --group-train "$INPUTS/eval_train.parquet" --group-val "$INPUTS/eval_val.parquet" \
  --output "$OUT" --local "$LOCAL" --epochs 20 --patience 5 \
  --trees 1000 --head-epochs 20 --record-train-ap --train-ap-size 300000 \
  --seeds 42 --models gat gine gine_gan
```

## 저장한 모델 검증과 재현 평가

`CACHE`는 `manifest.json`과 배열을 담은 논문 날짜 기준 캐시입니다. `RUNS`는 `config.json` 및 시드별 best가 있는 폴더 또는 이를 포함한 출력 루트입니다. LightGBM과 GNN 학습 폴더가 나뉘었으면 `--runs`에 둘 다 넘깁니다. 기본 채점은 9/7~8 저장 점수 대조 및 임계값 저장까지만 수행합니다. `--open-test`는 팀이 평가를 합의하고 모델과 설정을 동결한 실험의 재현에 사용합니다. 공통 Val 평가 절차는 저장소의 [공통 평가기](../../scripts/eval_predictions.py)를 따릅니다.

```bash
CACHE=/path/to/feature_cache
RUNS=/path/to/training_runs
EVAL=/path/to/evaluation
python colab/score_paper.py --study . --cache "$CACHE" --raw "$INPUTS/HI-Small_Trans.csv" \
  --runs "$RUNS" --out "$EVAL" --local "$LOCAL/scoring"
python colab/score_paper.py --study . --cache "$CACHE" --raw "$INPUTS/HI-Small_Trans.csv" \
  --runs "$RUNS" --out "$EVAL" --local "$LOCAL/scoring" --open-test
python colab/summarize_paper.py --study . --out "$EVAL"
```

`score_paper.py`는 저장한 검증 점수와 재생성 점수를 대조하고, 후속 기간을 열었을 때 검증 점수가 바뀌지 않는지 확인합니다. `summarize_paper.py`는 공통 지표 함수로 은행·시드별 AP, 검증 임계값 고정 F1, 일일 조사 한도별 발견 건수를 계산합니다. 두 클래스가 존재할 때 AP를 집계합니다. `detail_paper.py`는 당시 지급 방식 및 동점 민감도 분석을 재현합니다.

## 추가 실험 진입점

| 코드 | 실행 범위 |
| --- | --- |
| `colab/gan_controls.py`, `gan_diag.py`, `gan_rank.py`, `gan_factor.py` | 팀 보정층의 무증강·복제·보간 대조, 학습 점수와 순위 진단 |
| `colab/adv_train.py`, `joint_train.py` | GINe와 GAN 동시 학습 두 구현의 대조 조건 |
| `colab/variant_train.py` | 팀 Kaggle의 GAT·CGAN+GAT·MEGA 방식·SALT 방식·시간 가중치 실험. 공개 논문에서 일부 기법을 참고한 모델 |
| `analysis/WhiteEye_1215_입력대조.py` | 공통 LightGBM, 거래 정보만, 관계 특성 제거, 최근 24시간 이력 등의 입력 대조 |
| `analysis/WhiteEye_1215_GAN_보정층검증.py` | 기존 GINe를 동결해 보정층을 학습하고 실제 양성·복제·보간·GAN 대조를 저장 |
| `analysis/WhiteEye_1215_후속평가.py`, `make_comparison.py` | 재채점한 은행별 비교와 평가 후 선정한 5곳의 발표 표 재생성 |
| `analysis/WhiteEye_GAN_조사순위_추출.py`, `WhiteEye_GAN_조사예산_모델비교.py`, `WhiteEye_GAN_그룹발견_미탐유형_분석.py` | 은행·시드별 조사 예산, 순위 변화 및 오류 유형 분석 |
| [`validation_12epoch/`](validation_12epoch/README.md) | 성진님이 실행한 초기 구성 요소 A–D와 순위 분석. 전처리 및 모델 코드가 그때의 설정과 연결됨 |

팀 Kaggle 실행의 학습 명령 예시입니다. `TRAIN_RUN`에는 기존 학습의 `config.json`이 있는 폴더를 줍니다.

```bash
TRAIN_RUN=/path/to/runs/config_directory
python colab/adv_train.py --arm gan --seed 42 --cache "$CACHE" --run "$TRAIN_RUN" --out "$OUT/joint_v2"
python colab/variant_train.py --variant gat --arm gan --seed 42 \
  --cache "$CACHE" --run "$TRAIN_RUN" --out "$OUT/variants/gat"
```

후속 보정층과 LightGBM 대조는 `ARCHIVE` 안에 팀 모델의 `models/`가 있어야 합니다. 보정층은 인코더와 캐시 ID가 일치할 때만 불러옵니다. 100·150·200트리 대조는 `--fixed-trees`를 바꿔 모델마다 다른 출력 폴더에서 실행합니다.

```bash
ARCHIVE=/path/to/team_model_archive
python analysis/WhiteEye_1215_입력대조.py --study . --archive "$ARCHIVE" --cache "$CACHE" \
  --output "$OUT/history200" --arms no_relation --fixed-trees 200 --seeds 42 43 44
for seed in 42 43 44; do
  python analysis/WhiteEye_1215_GAN_보정층검증.py --study . --archive "$ARCHIVE" --cache "$CACHE" \
    --seed "$seed" --output "$OUT/heads/head$seed" --objective frontier --device cuda
done
python analysis/WhiteEye_1215_후속평가.py --study . --archive "$ARCHIVE" --cache "$CACHE" \
  --raw "$INPUTS/HI-Small_Trans.csv" --heads "$OUT/heads" --head-objective frontier \
  --ablation "$OUT/history200" --output "$OUT/exploratory" --open-test
```

### 코드 출처와 확인 범위

- [논문 날짜 기준 학습 코드와 에폭별 기록 방식](https://w1796618057-o2g355377.slack.com/archives/C0CQ3T6TY3T/p1797237683198829?thread_ts=1797228653.137929&cid=C0CQ3T6TY3T)
- [팀 기본 모델 비교 및 동시 학습 일부 결과](https://w1796618057-o2g355377.slack.com/archives/C0CQ3T6TY3T/p1797300515549149?thread_ts=1797228653.137929&cid=C0CQ3T6TY3T)
- [Kaggle 변형 실험 실행 코드](https://w1796618057-o2g355377.slack.com/archives/C0CQ3T6TY3T/p1797294906096699?thread_ts=1797228653.137929&cid=C0CQ3T6TY3T) · [Kaggle 학습 결과와 체크포인트](https://w1796618057-o2g355377.slack.com/archives/C0CQ3T6TY3T/p1797330658751599?thread_ts=1797228653.137929&cid=C0CQ3T6TY3T)
- [후속 LightGBM·보정층 실험 코드와 결과](https://w1796618057-o2g355377.slack.com/archives/C0CQ3T6TY3T/p1797321673643009?thread_ts=1797228653.137929&cid=C0CQ3T6TY3T)
- 간선 감소 실험의 완료 결과와 당시 전용 스크립트, 이웃 제거 MLP의 별도 학습본, Kaggle 변형의 9/9~18 평가 코드는 팀 공유본에서 확인이 필요한 상태입니다.
