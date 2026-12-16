# 12/15 GINe 입력 · 읽기 방식 변형 5개 + LightGBM 기준 (Kaggle 실행 기록, 탐색)

실행한 사람: 이성진 · 학습 코드: 전종문 `Run_Graph_Curves` ZIP(12/14 실행과 같은 ZIP) + 이 폴더의 패치

이 실험은 팀 요청이 아니라 **이성진이 돌린 탐색**이다. 공식 비교 결과로 쓰지 않는다.

## 무엇을 확인했나

12/14 GINe(실행 `3ae574ead72a8510`, [1214_all_bank_graph](../1214_all_bank_graph/README.md))와 다른 조건은 모두 같게 두고, 입력이나 읽기 방식 하나만 바꾸면 AP가 달라지는지 본다.

| 변형 | 바꾼 것 | 켜는 방법 |
|---|---|---|
| `gated` | 거래 표현을 합치는 읽기 방식(readout)을 코드에 있는 `gated`로 | `WE_READOUT=gated` |
| `gated_bins` | readout `gated_bins`: 수치 특성을 학습 구간 분위수 16칸으로 나눠 넣음 | `readout='gated_bins'` |
| `ports` | 포트 번호: 노드마다 상대 계좌를 처음 거래한 순서로 번호 매김(Multi-GNN, Egressy et al. 2024 4.2절 — 패치 주석 기준). 앞선 거래만 쓰므로 미래 정보 없음 | `WE_PORTS=1` |
| `ego` | 점수 낼 거래의 양 끝 계좌에 표시 벡터를 더함 | `WE_EGO=1` |
| `ports_ego` | 포트 번호 + ego 표시 | 둘 다 |
| `lightgbm` | 같은 코드 · 같은 데이터의 LightGBM(기준) | `--models lightgbm` |

조건(12/14와 같음): 학습 9/2~5 전체 은행, 선택 9/6, 비교 9/7~8(개발 비교 구간, 독립 테스트 아님), 은행 001 · 012 · 070, 시드 42 · 43 · 44, 최대 12에폭 · 3에폭 연속 나아지지 않으면 중단.

## 실행

| Kaggle 노트북 | 장비 | 변형 | 실행 ID | 시간 |
|---|---|---|---|---|
| `faitruee/whiteeye-numenc-paper4` → [`kaggle/whiteeye-numenc-paper4.py`](kaggle/whiteeye-numenc-paper4.py) | T4 두 장 | gated · ports · ego · ports_ego 동시에 | `7be87630dc60fc7b` | 2.73h |
| `faitruee/whiteeye-numenc-gated-bins` → [`kaggle/whiteeye-numenc-gated-bins.py`](kaggle/whiteeye-numenc-gated-bins.py) | T4 한 장 | gated_bins | `a6ec185fd7bb4ab7` | 시드당 26~38분 |
| `faitruee/whiteeye-numenc-lightgbm` → [`kaggle/whiteeye-numenc-lightgbm.py`](kaggle/whiteeye-numenc-lightgbm.py) | CPU | lightgbm | `16a32882f2c3dcb9` | 시드당 8~11분 |

- 패치 원문: [`kaggle/paper4_patches.py`](kaggle/paper4_patches.py)(실행 때 출력 폴더에 저장한 그대로). gated_bins는 실행 파일 안에서 같은 방식으로 고친다.
- 설정: [`config_7be87630dc60fc7b.json`](config_7be87630dc60fc7b.json). `ports`가 데이터 준비 코드(`data.py`)를 바꾸므로 `data_id`가 12/14와 다르다(`b2cc8e85…`). LightGBM · gated_bins는 12/14와 같은 `a960997238a03f2e`이고, LightGBM은 코드 해시(`source`)까지 12/14와 같다.
- 실행별 로그: [`logs/`](logs/)

## 결과 (9/7~8, 시드 3개 평균 AP / 시드별 하루 500건 발견)

| 변형 | 001 (22건) | 012 (28건) | 070 (133건) | best 에폭(42 · 43 · 44) |
|---|---|---|---|---|
| GINe 12/14(기준) | .529 / 22 · 22 · 21 | .694 / 28 · 28 · 28 | .0013 / 3 · 1 · 0 | 2 · 11 · 3 |
| gated | .521 / 22 · 22 · 22 | .693 / 28 · 28 · 28 | .0014 / 2 · 2 · 2 | 5 · 8 · 6 |
| gated_bins | **.629** / 22 · 22 · 22 | .659 / 28 · 27 · 28 | .0013 / 1 · 1 · 3 | 5 · 7 · 4 |
| ports | .522 / 22 · 22 · 21 | .666 / 28 · 28 · 28 | .0013 / 1 · 1 · 3 | 5 · 4 · 3 |
| ego | .506 / 22 · 22 · 22 | .662 / 28 · 28 · 28 | .0013 / 1 · 2 · 0 | 6 · 3 · 3 |
| ports_ego | .528 / 22 · 22 · 22 | .673 / 28 · 28 · 28 | .0013 / 1 · 1 · 1 | 4 · 4 · 3 |
| LightGBM(같은 코드) | **.714** / 22 · 22 · 22 | **.755** / 27 · 27 · 27 | .0013 / 1 · 1 · 0 | – |

- 포트 번호 · ego 표시 · 게이트식 읽기는 GINe보다 낫지 않았다(012는 오히려 −.02~−.03).
- `gated_bins`만 001 AP가 +.10 올랐지만 012는 −.035 내려가 한쪽 은행 결과다. 시드 3개 · 은행 2곳이라 효과라고 말하지 않는다.
- 같은 데이터 · 같은 코드의 LightGBM이 001 · 012 모두 가장 높다(대천 님 12/14 전체 은행 LightGBM .70~.72 · .74~.77과 같은 범위).
- 070은 모든 변형이 무작위 수준이다.

## 막힌 곳과 푼 방법 (트러블슈팅)

| 문제 | 원인 | 해결 |
|---|---|---|
| 변형 4개를 따로 돌리면 데이터 준비(약 150초)와 캐시 만들기가 네 번 반복됨 | 변형마다 `whiteeye_all_bank.run`이 캐시를 새로 만듦 | `--prepare-only`로 캐시를 한 번 만들고, 네 실행은 `--reuse-cache`로 같은 캐시를 읽게 함 |
| 공유 코드를 고쳐야 변형을 켤 수 있는데 원본 ZIP은 바꾸면 안 됨 | 코드 해시로 실행 ID를 정하는 구조 | ZIP은 그대로 두고, 실행할 때 문자열 치환 패치를 적용. 바꿀 자리가 **정확히 한 곳**이 아니면 `assert`로 멈춰 엉뚱한 곳을 고치지 않게 함. 적용한 패치는 출력 폴더에 함께 저장 |
| 네 변형을 GPU 두 장에 나눠야 함 | 한 장에 몰리면 다른 한 장이 놂 | GPU 두 장에 둘씩 번갈아 배정(`CUDA_VISIBLE_DEVICES`), 30초 간격으로 시작, `OMP_NUM_THREADS=1` |
| 실행 중 진행 상황을 볼 수 없음 | Kaggle API는 끝난 버전의 로그만 줌 | 15분마다 변형별 최근 에폭 AP를 노트북 출력에 찍어, 끝난 뒤 로그로 진행을 되짚을 수 있게 함 |
| 한 변형이 실패해도 나머지가 끝날 때까지 모름 | 동시 실행 | 끝난 뒤 종료 코드를 모아 출력(`exit codes {'gated': 0, 'ports': 0, 'ego': 0, 'ports_ego': 0}`)하고, 실패한 변형만 로그 끝 3,000자를 보여 줌 |
| 출력 용량 | 에폭별 가중치 · 캐시 | 실행 끝에 `models_by_epoch/` · `cache/`를 지움 |
| 같은 이름 입력 파일이 여러 개면 엉뚱한 파일을 읽을 수 있음 | 입력이 Dataset 세 개(공개 원본 · 코드 · 평가 묶음)에서 옴 | 파일 이름으로 찾되 정확히 하나가 아니면 멈추고, 원본 CSV · 코드 ZIP · 평가 묶음은 SHA-256까지 확인 |

## 파일 위치

- 결과 전체(실행별 `results.csv` · 학습 곡선 · 은행별 지표): Kaggle 노트북 출력. 모델 파일은 저장소 · Drive에 올리지 않음
- 슬랙: 공유하지 않음
