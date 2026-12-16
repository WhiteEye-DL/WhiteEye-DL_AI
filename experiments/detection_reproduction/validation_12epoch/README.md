# WhiteEye 추가 검증 실험 실행 안내

대상은 성진님이 완료한 12에폭 전체 은행 공동 학습 실행 `3ae574ead72a8510`입니다. 9/2~5 학습, 9/6 내부 검증, 9/7~8 개발 비교, 대상 은행 001·012·070, 시드 42·43·44를 사용합니다. 기존 4에폭 실행과 별개입니다. 메인 결과와 코드 폴더는 읽기 전용 입력으로 사용합니다.

## 1. 준비할 파일

- 이 폴더에는 추가 검증 실행기, 표·그림 코드, 해당 12에폭 학습 소스가 들어 있습니다.
- `--main-run`은 `config.json`과 `seed_42`, `seed_43`, `seed_44`가 직접 들어 있는 **12에폭 결과 폴더**입니다. 실행기에서 설정 해시로 실험 ID를 확인합니다.
- 각 시드의 `gine`과 `gine_gan`에 은행별 `pred_dev.parquet`, `pred_compare.parquet`가 필요합니다. `gine_gan/training.json`으로 채택 여부도 확인합니다. 이것과 전처리 캐시가 있으면 순위 분석을 CPU에서 바로 실행할 수 있습니다.
- 구성 요소 비교에는 `gine/best.pt`, `gine_gan/encoder.json`, `generated.npz`, `generation.json`, 그리고 `gine_gan/gan_models_by_epoch/epoch_024.pt` 또는 `gine_gan/generator_checkpoint/progress_*.pt`가 더 필요합니다. `gine_gan/models_by_epoch`에는 D가 실제 적용되지 않은 시드의 보정층도 분석할 수 있는 진단용 가중치가 있습니다. 성진님이 실행한 환경의 원본 결과 폴더를 우선 사용해 주세요. 공유용 결과 ZIP에는 중간 저장 파일이 빠져 있을 수 있습니다.
- `--cache`에는 `manifest.json`과 `.npy` 배열이 있는 기존 캐시 폴더 또는 그 상위 `cache` 폴더를 줍니다. 데이터 ID가 같은지 확인합니다. 캐시가 전혀 없으면 `--inputs`에 `HI-Small_Trans.csv`, `eval_train.parquet`, `eval_val.parquet`가 있는 폴더를 주면 추가 실험 출력 폴더에서 캐시를 구축합니다. 캐시가 Drive에만 있으면 로컬 SSD로 옮겨두면 그래프 임베딩을 다시 추출할 때 빨라집니다.

공용 입력은 [팀 전처리 입력 폴더](https://drive.google.com/drive/folders/1sLHEZ9xbS1VigeTSjKpV49pqGZtIHzJe)를 사용하세요. 원본 CSV의 바로가기가 열리지 않으면 [IBM 공개 배포본](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)의 `HI-Small_Trans.csv`를 사용합니다. 원본 SHA256은 `b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040`입니다.

## 2. Kaggle이나 Linux에서 실행

이 폴더에서 아래 순서대로 실행하세요. 예시의 절대 경로 두 개를 실제 결과 및 캐시 폴더로 바꾸면 됩니다. CUDA 연산 재현을 위해 메인 실험을 실행한 T4 환경을 우선 사용해 주세요.

```bash
python -m pip install -q -r requirements.txt

# 순위 분석만 먼저 실행할 때
python run_validation.py --mode rank --device cpu \
  --main-run /path/to/3ae574ead72a8510 --cache /path/to/cache \
  --output /kaggle/working/whiteeye_additional_results

# 순위 분석과 구성 요소 비교를 한 번에 실행할 때
python -u run_validation.py --mode both --device cuda \
  --main-run /path/to/3ae574ead72a8510 --cache /path/to/cache \
  --output /kaggle/working/whiteeye_additional_results
```

Colab에서는 이 폴더에서 같은 명령을 실행하고, 캐시와 체크포인트의 실제 Drive 경로를 인자로 넘깁니다.

## 3. 실행마다 무엇을 비교하나

### 실험 1. 모델 구성 요소 A–D

| 조건 | 입력과 학습 |
|---|---|
| A | 메인 GINe의 저장 점수 |
| B | 동결 GINe 위 보정층. BCE에 이미 사용된 원본 양성 16건 중 앞 8건을 순위 손실에도 사용 |
| C | D의 최종 생성 벡터마다 그 벡터의 실제 학습 양성 앵커를 하나씩 복제. B와 같은 보정층 사용 |
| D | 메인 GINe+GAN의 실제 채택 점수. 가능하면 검증 최고 학습 에폭의 보정층 가중치로 진단용 결과도 별도 산출 |

B·C는 D와 같은 구조, 초기화, 최적화 설정, 학습 거래 표본, 원본 BCE 배치, 동일 지급 방식의 고득점 정상 표본, 순위 손실을 사용합니다. D가 해당 시드에서 실제로 사용한 에폭과 갱신 횟수에 맞춥니다. B의 순위 손실용 원본 양성은 C·D의 별도 추가 슬롯과 같은 방식으로 지급 방식을 맞춘 표본이 아니므로 B→C는 미탐 위험 선택·복제가 함께 반영된 차이입니다. C→D는 같은 슬롯 수와 앵커의 은행·지급 방식 구성에서 복제 벡터를 생성 벡터로 바꾼 비교입니다.

GAN 벡터 생성 시 저장된 생성기와 시드를 다시 사용합니다. 원본 `generated.npz`의 벡터·순서·지급 방식과 후보 및 통과 수를 모두 대조한 후에만 C의 앵커를 확정합니다. 저장소의 양성 벡터 총수 대신 실제 D 보정층에 투입된 최종 벡터 수에 맞춥니다. 다른 GPU에서 수치 차이로 최종 샘플이 바뀌거나 체크포인트가 누락되면 `status.json`을 공유해 주세요. 우선 원본 환경·산출물을 확인한 뒤 해당 시드만 복구할 수 있습니다. 새로 학습한 생성기로 기존 D를 대체하지 않습니다.

메인과 같이 9/6 세 은행 평균 AP와 동점 기대 발견률을 순서대로 비교합니다. 보정층이 초기 기준보다 개선되지 않으면 A 점수로 복귀합니다. F1 임계값은 은행·조건별 9/6에서 정합니다. 보정 후 학습된 에폭의 진단 점수는 채택 점수와 별개로 저장합니다. D의 진단용 에폭 가중치가 없으면 해당 시드에서 진단 결과만 누락으로 남고, D의 채택 점수는 메인 예측을 사용합니다.

### 실험 2. 미탐 거래의 순위 변화

저장된 A·D 예측을 원본 거래 ID와 날짜로 재정렬해 전체 후보와 대조하고 캐시의 정답을 적용합니다. 같은 날짜는 점수 내림차순, 동점은 원본 거래 ID 오름차순으로 정렬합니다. 기준 GINe 순위 구간은 1~50, 51~100, 101~500, 501위 이후입니다. K마다 공통 탐지·추가 탐지·탐지 손실·공통 미탐, 구조화된 사례, 순위 중앙값, 구제율·유지율·순증가를 산출합니다.

`pairing_audit.csv`에는 보정층 채택 에폭과 저장 점수의 정확한 일치 여부가 남습니다. 보정층 미채택 시 부동소수점 오차 범위만 허용하고, 순위 계산은 원본에 저장된 점수를 그대로 사용합니다.

결제 방식은 캐시의 학습 범주 사전을 사용합니다. 신규 계좌쌍은 은행이 볼 수 있는 9/1 이후 양방향 쌍의 과거 거래가 없는 경우입니다. 반복 거래는 같은 송신→수신 쌍의 이전 거래가 있는 경우로 정의합니다. 분 단위 시간이 같은 거래는 과거 기록에서 제외합니다. 동일 거래가 여러 시드에 포함되고 세부 그룹 표본이 작으므로, 집계는 은행·시드별로 보고 표본 5개 미만은 해석을 제한합니다.

## 4. 연산과 재개

- 순위 분석은 저장된 예측과 캐시로 CPU에서 실행됩니다. 캐시를 읽을 수 있는 로컬 SSD에서는 수분 이내로 예상합니다. Drive 입출력 또는 캐시 재생성 시간은 별도입니다.
- 실험 1은 시드별 보정층 2개만 새로 학습합니다. 보정층당 최대 8에폭 × 96회이고, 실제 횟수는 D 실행 로그에 맞춥니다. 기존 임베딩과 GAN 생성기 가중치를 모두 읽을 수 있다면 T4에서 전체 약 10~30분을 예상합니다. 재추출이 필요하면 20~60분 정도 여유를 두세요. 실제 소요 시간은 저장 위치와 누락된 임베딩 블록 수에 좌우됩니다.
- 기존 임베딩 블록을 먼저 대조하고 부족한 블록만 새 `OUTPUT`에 계산합니다. 보정층은 매 25갱신과 에폭 끝에 두 슬롯으로 중간 저장합니다. 런타임이 끊기면 동일한 `OUTPUT`, 코드, 입력, 장치로 다시 실행하세요. 원본 메인 그래프 모델과 GAN 학습에는 손대지 않습니다.

## 5. 제출할 결과

- `components/` 전체, `rank_analysis/` 전체, `status.json`, 터미널 로그를 압축해서 보내주세요. 핵심 파일은 `model_bank_seed.csv`, `deployed_results.csv`, `diagnostic_results.csv`, `summary.csv`, `paired_differences.csv`, `paired_delta_AP.png`, `embedding_distances.csv`, `embedding_quality.png`, `transaction_ranks.csv`, `bank_seed_k.csv`, `added_and_lost_cases.csv`, `rank_scatter.png`, `rank_band_matrix.png`, 각 `report.md`입니다.
- 실험 1은 `components/seed_<시드>/`의 `generation_audit.json`, `augmentation_composition.csv`, `comparison_audit.json`도 포함해 주세요. 확인할 수 없는 시드나 진단 조건이 있으면 `status.json`과 누락 경로를 알려주세요.
- 9/7~8은 개발 비교 구간으로 표기합니다. GINe+GAN의 발견 건수가 같아도 어떤 거래가 추가되고 빠졌는지 함께 확인합니다. 결과가 좋아 보이는 은행이나 시드만 추리지 않습니다.
