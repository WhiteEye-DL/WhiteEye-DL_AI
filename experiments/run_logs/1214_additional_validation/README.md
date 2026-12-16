# 12/14~15 GINe+GAN 추가 검증 2가지: 구성 요소 A~D · 조사 순위 변화 (Kaggle 실행 기록)

실행한 사람: 이성진 · 요청: 전종문(12/14 DM) · 검증 코드: 전종문 `WhiteEye_Additional_Validation_Code.zip`

이 폴더에는 **실행 기록만** 있다. 검증 코드는 전종문 님 PR #15(`experiments/detection_reproduction/validation_12epoch/run_validation.py`)에 있다.

## 무엇을 확인했나

12에폭 전체 은행 실행 `3ae574ead72a8510`([1214_all_bank_graph](../1214_all_bank_graph/README.md))의 GINe+GAN이 GINe보다 나은 이유가 어느 단계에서 생기는지 보려는 두 실험이다.

1. **구성 요소 A~D**: A = GINe, B = 원본 거래 보정층, C = 미탐 위험 양성 복제 보정층, D = 기존 GINe+GAN. B−A(보정층), C−B(복제), D−C(GAN 생성)를 같은 은행 · 시드끼리 비교한다.
2. **조사 순위 변화**: 같은 거래의 하루 순위를 GINe와 GINe+GAN으로 대조해, 하루 50 · 100 · 500건 안에서 새로 찾은 거래 · 놓친 거래를 센다.

조건은 원 실행과 같다. 은행 001 · 012 · 070, 시드 42 · 43 · 44, 모델 선택은 9/6, 비교는 9/7~8(개발 비교 구간이고 최종 성능이 아니다).

## 실행

| Kaggle 노트북 | 장비 | 무엇을 | 실행 파일 |
|---|---|---|---|
| `faitruee/whiteeye-additional-validation` | T4 | `run_validation.py --mode both --device cuda` (실험 1 · 2) | [`kaggle/whiteeye-additional-validation.py`](kaggle/whiteeye-additional-validation.py) |
| `faitruee/whiteeye-addval-rank-cpu` | CPU | `--mode rank --device cpu` (실험 2만, 대조용) | [`kaggle/whiteeye-addval-rank-cpu.py`](kaggle/whiteeye-addval-rank-cpu.py) |

- 입력: 원본 CSV(SHA-256 `b19d39f5…`) · 평가 묶음 · 검증 코드 ZIP(`a92f6fa6…`) + 원 실행 노트북 `faitruee/whiteeye-curves-gine`의 출력(실행 ID 폴더 `3ae574ead72a8510`, GAN 임베딩 블록 237개)
- 걸린 시간: 약 4분(T4). 시드별로 저장된 GAN 생성기로 벡터를 다시 만들어 원본과 대조하는 단계가 대부분이다.
- 상태: [`status.json`](status.json) — 막힌 비교 없음(`comparisons_blocked: []`)

## 결과

### 실험 1: 구성 요소 (9/7~8, 시드 평균) — 원본 [`report_components.md`](report_components.md)

| 은행 | A GINe | B 보정층 | C 복제 | D GAN | 하루 500건 발견 |
|---|---|---|---|---|---|
| 001 | .5287 | .5253 | .5251 | .5253 | 21.67 (모두 같음) |
| 012 | .6940 | .6966 | .6971 | .6970 | 28.00 (모두 같음) |
| 070 | .00134 | .00134 | .00134 | .00134 | 1.33 (모두 같음) |

- AP 차이는 **보정층을 붙인 단계(B−A)에서만** 보인다: 001 −.0034, 012 +.0026.
- 복제(C−B)와 GAN 생성(D−C)의 차이는 ±.0005 안이고, 발견 수 차이는 모든 은행에서 0이다.

### 실험 2: 조사 순위 변화 — 원본 [`report_rank.md`](report_rank.md)

- 27개 조합(은행 3 × 시드 3 × K 3)에서 GAN으로 **새로 찾은 양성은 0건**이다.
- 놓친 양성은 001 하루 50건에서 시드 42 · 44 각 1건.
- 070은 하루 500건 안 공통 탐지가 시드 42 3건 · 43 1건 · 44 0건뿐이고 나머지는 둘 다 놓쳤다.
- 그림: [`rank_scatter.png`](rank_scatter.png) · [`rank_band_matrix.png`](rank_band_matrix.png)

## 확인한 것

- 원본 예측 parquet로 하루 K=50 · 100 · 500의 공통 탐지 · 추가 · 손실 · 공통 미탐을 따로 다시 세어 `bank_seed_k.csv` 27줄과 모두 같았다.
- CPU에서 순위 분석만 따로 돌린 결과(`whiteeye-addval-rank-cpu`)도 T4 결과와 같았다.
- A와 D의 점수가 원 실행 결과표의 GINe · GINe+GAN 평균 AP와 같았다(원 실행을 그대로 읽었다는 확인).
- 시드마다 저장된 생성기로 GAN 벡터를 다시 만들어 원본과 대조 통과(`generation_audit.json` `replayed_and_verified=true`).

## 막힌 곳과 푼 방법 (트러블슈팅)

| 문제 | 원인 | 해결 |
|---|---|---|
| 원 실행 결과(임베딩 · 예측 수백 MB)를 새 노트북에 넣어야 함 | 다시 Dataset으로 올리면 시간이 오래 걸리고 버전이 갈릴 수 있음 | 원 실행 노트북 `whiteeye-curves-gine`의 출력을 **노트북 입력(kernel source)**으로 바로 붙임. 실행 파일이 `/kaggle/input` 아래에서 실행 ID 폴더가 정확히 하나인지 확인하고, 아니면 멈춤 |
| 검증 코드가 학습 코드 ZIP을 안에 품은 이중 ZIP | 검증 코드가 학습 코드(`WhiteEye_Training_Curves_Code.zip`)를 불러 씀 | 바깥 ZIP을 푼 뒤 안쪽 ZIP을 같은 폴더에 한 번 더 풀게 함 |
| 결과가 맞는지 혼자서는 판단 어려움 | 순위 집계는 동점 처리 · 날짜 경계에 따라 달라질 수 있음 | 같은 분석을 CPU 노트북으로 한 번 더 돌려 대조하고, 원본 예측으로 27줄을 따로 다시 셈 |
| GINe+GAN 시드 43이 GINe와 같은 결과 | D의 선택 에폭이 0(보정층 미채택 → GINe로 돌아감, 로그 `D selected epoch 0`) | 오류가 아니라 설계대로. 보고서에 따로 적음 |

## 파일 위치

- 전체 결과(구성 요소별 학습 기록 · 순위 표 CSV): 이성진 로컬 `docs/실험결과/추가검증_1214`(Kaggle 노트북 출력 그대로)
- 슬랙: #03 12/15 09:16(요약)
