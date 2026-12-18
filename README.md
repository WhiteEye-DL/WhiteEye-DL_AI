<div align="center">

# 🧪 WhiteEye-DL_AI

**데이터 검증 · 공통 평가 · 탐지 모델(GINe+GAN) 실험 · RAG 법령 검색과 검증기**

![기간](https://img.shields.io/badge/%EA%B8%B0%EA%B0%84-2026.12.08%20~%2012.18-0A0A0A?style=flat-square) ![역할](https://img.shields.io/badge/%EB%8B%B4%EB%8B%B9-%EB%8D%B0%EC%9D%B4%ED%84%B0%20%C2%B7%20%EA%B3%B5%ED%86%B5%20%ED%8F%89%EA%B0%80%20%C2%B7%20%EB%94%A5%EB%9F%AC%EB%8B%9D-FF5A4E?style=flat-square) ![branch](https://img.shields.io/badge/PR-main%20%E2%86%90%20feat%2F%20exp%2F-6B6B6B?style=flat-square)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![PyG](https://img.shields.io/badge/PyTorch%20Geometric-3C2179?style=flat-square&logo=pyg&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-2E7D32?style=flat-square) ![Polars](https://img.shields.io/badge/Polars-CD792C?style=flat-square&logo=polars&logoColor=white)

[서비스 화면](https://whiteeye-six.vercel.app/) · [프로젝트 안내](https://whiteeye-dl.github.io/) · [조직](https://github.com/WhiteEye-DL) · [BE](https://github.com/WhiteEye-DL/WhiteEye-DL_BE) · [FE](https://github.com/WhiteEye-DL/WhiteEye-DL_FE) · [실험 기록표](experiments/README.md)

</div>

---

> **핵심 질문** — 은행 한 곳이 볼 수 있는 거래만으로 위험 점수를 매길 때, 계좌 간 거래 관계를 학습하고 낮게 평가된 이상거래를 보강하면 같은 검토량에서 이상거래를 더 앞 순위에 놓을 수 있을까?

> ✅ **프로젝트 종료(2026-12-18)** — 아래 결과가 최종이에요. 최종 보고서 · 발표 수치와 같습니다.

## 🔁 흐름

```mermaid
flowchart LR
  A["💳 HI-Small 원본<br/>거래 5,078,345건"] --> B["✂️ 날짜순 분할<br/>학습 9/1~6 · 검증 9/7~8 · 평가 9/9~18"]
  B --> C["거래 8 · 이력 36 · 관계 8 특성<br/>(거래 시점 이전만)"]
  B --> D["은행별 관측 거래 그래프<br/>(전날까지)"]
  C --> E["LightGBM"]
  D --> G["GAT · GINe · GINe+GAN"]
  C --> G
  E --> F["공통 평가<br/>은행별 AP · Recall@50"]
  G --> F
  F --> H["서비스용 점수 파일<br/>tx_id · day · score · rank_in_day · model_run_id"]
```

## 🧠 제안 모델 GINe+GAN

1. **관계 학습(A · B)** — GINe가 계좌의 과거 거래를 받은 방향 · 보낸 방향으로 나눠 모으고, 현재 거래 특성과 합쳐 32차원 거래 임베딩과 기준 점수를 만들어요. 학습 뒤 동결해요.
2. **놓치기 쉬운 사례 보강(C · D · E)** — 같은 지급 방식에서 정상 거래 점수 상위 5% 경계보다 낮게 평가된 실제 이상거래를 약 3배 자주 뽑고, 조건부 GAN이 비슷한 임베딩을 만들어요(선별 사례 35% + 가까운 이상거래 4건 65%). 범위를 벗어나거나 정상에 가까운 것 · 중복은 버려요.
3. **순위 보정(F · G · H)** — 만든 이상 사례가 점수 높은 정상 거래보다 위에 오도록 작은 보정층만 순위 손실로 학습하고, 보정값은 logit 기준 한도 안(코드 기본 ±0.8, 최종 비교판 ±0.4)으로 묶어요. 검증 구간에서 나아졌을 때만 보정 점수를 써요.

GAN이 만드는 것은 실제 거래가 아니라 **학습용 임베딩**이고, 실제 채점에는 실제 거래만 들어가요.

## 📊 결과 (평가 9/9~18 · 시드 42·43·44 평균 · 은행별 관측 범위)

| 모델 | 평균 AP (발표 비교용 5개 은행) | 평균 Recall@50 |
|---|:---:|:---:|
| **GINe+GAN (Ours)** | **0.66324** | **85.23%** |
| GINe | 0.66054 | 85.08% |
| GAT | 0.62128 | 83.47% |
| LightGBM (47열) | 0.60401 | 82.22% |

| 은행 | GINe+GAN | GINe | GAT | LightGBM |
|---|:---:|:---:|:---:|:---:|
| 001 | 0.76802 | 0.76319 | 0.67307 | 0.70014 |
| 001267 | 0.88740 | 0.88478 | 0.86774 | 0.88552 |
| 0213 | 0.09266 | 0.09026 | 0.05944 | 0.02923 |
| 011 | 0.89229 | 0.89021 | 0.88244 | 0.79634 |
| 012 | 0.67584 | 0.67428 | 0.62370 | 0.60882 |

> ⚠️ **읽는 법** — 위 표는 평가 결과를 본 뒤 고른 5개 은행의 **사후 비교**예요. GINe+GAN은 평가 구간을 연 뒤 보정 한도를 ±0.4 등으로 고친 판, LightGBM은 관계 특성 8개를 뺀 47열 · 트리 200개 고정 설정이에요. 처음 정한 **24개 은행 기준**에서는 LightGBM(55열, 트리 수 검증 선택) 평균 AP 0.696이 가장 높았고, GINe+GAN은 검증 구간에서 보정층이 채택되지 않아 GINe와 같은 0.634였어요(GAT 0.624). GINe 대비 개선 폭(+0.0027)의 통계적 유의성은 확인하지 않았어요.

보조 분석: 저장된 GINe에서 이웃 정보를 빼면 검증 구간 평균 AP가 0.021 떨어졌고, GAN 생성 임베딩은 품질 검사 통과 81% · 원본과 같은 벡터 0%였지만 단순 보간과 지표가 거의 같았어요.

## 🗂️ 코드 · 기록 위치

| 무엇 | 어디 |
|---|---|
| 공통 전처리 · 평가기 · LightGBM 기준 | `src/whiteeye/data` · `features` · `baselines` · `evaluate.py` ([사용법](docs/common_data_eval.md)) |
| 은행별 탐지 모델 학습 · 평가(GAT · GINe · GINe+GAN, `augment.py`) | [#15 `exp/detection-reproduction`](https://github.com/WhiteEye-DL/WhiteEye-DL_AI/pull/15) `experiments/detection_reproduction/` |
| Kaggle 실행 기록(전체 은행 학습 · 추가 검증 · 변형 탐색) | [`experiments/run_logs/`](experiments/run_logs/) · [실험 기록표](experiments/README.md) |
| RAG 법령 지식베이스 · 검색 평가(EXP-15) | [`src/whiteeye/rag/`](src/whiteeye/rag/README.md) · `experiments/rag/` |
| 분석 의견 검증기 · 모의 보고서 초안 | `src/whiteeye/review/` ([검증기 설명](docs/review_validator.md)) — BE가 사본으로 씀 |
| 서비스 점수 파일 만들기 | `exp/bank070-weekend` 브랜치 `make_be_input.py` (`--bank` · `--days`) |

## BE에 전달하는 파일

- 모델 점수 `scores_<model_run_id>.parquet` — `tx_id`, `day`, 원점수 `score`, `rank_in_day`, `model_run_id`
- 모의 규칙 결과 `rule_hits.parquet` — `tx_id`, `rule_id`, `reason_text`
- 재생 거래와 점수 파일은 같은 `tx_id`를 사용합니다. 정답 라벨 · 분할 · 패턴/그룹 ID는 BE 서빙 파일에서 제외합니다.
- 최종 시연: 001 은행 9/9 거래 11,384건 · GINe+GAN 시드 42 점수(이 시드는 보정층이 채택되지 않아 GINe와 같은 점수예요)

[BE 데이터 계약](https://github.com/WhiteEye-DL/WhiteEye-DL_BE/blob/main/docs/API.md)

## 📏 공통 규칙

| | |
|---|---|
| 🗂️ **같은 기준** | 모든 모델은 같은 데이터 버전 · 같은 시간순 분할 · 같은 `evaluate.py`로 잽니다 |
| ⏳ **누수 금지** | 예측 시점 이전 거래만 그래프 · 특성에 넣어요. 정규화 · 재표본화도 Train 기준 |
| 🎯 **지표** | 양성이 약 0.1%라 정확도는 안 써요 — **평균 정밀도(AP) · 하루 상위 50건 발견율(Recall@50)**을 은행별로 구해 평균합니다 |
| 🔒 **검증·평가 분리** | 모델 · 설정은 검증(9/7~8)에서 고르고, 평가(9/9~18)는 마지막에 채점합니다. 평가를 연 뒤 바꾼 설정은 「사후」로 표시해요 |
| 🔢 **EXP 번호** | 실험 한 건 = [실험 기록표](experiments/README.md) 한 줄. 브랜치 · PR · 슬랙에 같은 번호 |

## 📁 구조

```text
data/            원본 · 중간 · 가공 데이터 (커밋 안 함, 폴더만 유지)
  raw/ interim/ processed/
src/whiteeye/
  data/          정제 · 시간순 분할
  features/      거래 · 이력 · 관계 특성(누수 점검 포함)
  graph/         계좌 그래프 구성
  baselines/     규칙 · LightGBM · MLP
  models/        스냅숏 그래프 모델(예비)
  rag/           법령 조각 · 검색 평가
  review/        분석 의견 검증기 · 모의 보고서
  service/       서비스 전달 형식
  evaluate.py    공통 평가 코드 (하나만)
configs/         실험 설정
experiments/     실험 기록표 · run_logs(Kaggle 실행 기록) · rag
notebooks/       EDA · 실험 노트북
models/          학습된 모델 (커밋 안 함)
tests/           테스트
```

## 💾 데이터

**IBM AMLworld HI-Small** 하나만 썼어요 — 합성 거래 5,078,345건(2022-09-01~18) · 계좌 515,088개 · 은행 30,528개, 자금세탁 라벨 5,177건(0.102%). 은행 번호는 원본 문자열로 읽어요(`012`와 `0012`는 다른 은행).

> 원본 데이터는 **커밋하지 않아요.** `data/raw/`에 받아 두고 공유는 팀 드라이브로 합니다.

## 🚀 시작하기

```bash
git clone https://github.com/WhiteEye-DL/WhiteEye-DL_AI.git
cd WhiteEye-DL_AI
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

> 공통 실험 환경과 GPU 실행 방법은 [공통 데이터·평가기 사용법](docs/common_data_eval.md)을 확인하세요.

## 🌿 브랜치 · PR

```text
main ←  feat/gnn-graphsage   기능
     ←  exp/EXP-12-sage-k10  실험
     ←  fix/ · docs/ · refactor/ · data/
```

- 기본 브랜치는 `main`이에요. 작업 브랜치에서 변경하고 PR로 `main`에 반영합니다.
- 브랜치 앞부분대로 PR 라벨이 자동으로 붙어요 (`feat` → enhancement, `exp` → experiment …).
- PR 제목은 **`[종류/이름] 내용`** — 예: `[exp/seongjin] EXP-12 GraphSAGE 이웃 샘플링`
- 커밋 예: `exp: EXP-12 GraphSAGE 이웃 샘플링 [10,5]`
- 전체 규칙: [GitHub 컨벤션](https://github.com/WhiteEye-DL/.github/blob/main/CONTRIBUTING.md)

<div align="center">
<sub>🐦‍⬛ 흰 눈은 먼저 알아챕니다 · WhiteEye-DL · iM Digital Banker Academy 딥러닝 프로젝트</sub>
</div>
