<div align="center">

# 🧪 WhiteEye-DL_AI

**데이터 검증 · 공통 평가 · 기준 모델과 딥러닝 비교**

![기간](https://img.shields.io/badge/%EA%B8%B0%EA%B0%84-2026.12.08%20~%2012.18-0A0A0A?style=flat-square) ![역할](https://img.shields.io/badge/%EB%8B%B4%EB%8B%B9-%EB%8D%B0%EC%9D%B4%ED%84%B0%20%C2%B7%20%EA%B3%B5%ED%86%B5%20%ED%8F%89%EA%B0%80%20%C2%B7%20%EB%94%A5%EB%9F%AC%EB%8B%9D-FF5A4E?style=flat-square) ![branch](https://img.shields.io/badge/PR-main%20%E2%86%90%20feat%2F%20exp%2F-6B6B6B?style=flat-square)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![PyG](https://img.shields.io/badge/PyTorch%20Geometric-3C2179?style=flat-square&logo=pyg&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-2E7D32?style=flat-square) ![Polars](https://img.shields.io/badge/Polars-CD792C?style=flat-square&logo=polars&logoColor=white)

[모니터링 시안](https://whiteeye-six.vercel.app/) · [프로젝트 안내](https://whiteeye-dl.github.io/) · [조직](https://github.com/WhiteEye-DL) · [BE](https://github.com/WhiteEye-DL/WhiteEye-DL_BE) · [FE](https://github.com/WhiteEye-DL/WhiteEye-DL_FE) · [실험 기록표](experiments/README.md)

</div>

---

> **핵심 질문** — 같은 일별 검토 건수에서 계좌 관계와 거래 이력을 활용하면 더 많은 자금세탁 라벨 거래를 찾을 수 있을까?

공통 데이터 처리, 평가기, 기준 모델과 GPU 노트북은 [`feat/common-data-eval`](https://github.com/WhiteEye-DL/WhiteEye-DL_AI/tree/feat/common-data-eval)에서 작업 중입니다. 최종 모델은 공통 검증 결과로 선정합니다.

## 🔁 흐름

```mermaid
flowchart LR
  A["💳 원본 CSV<br/>HI-Small 약 508만 건"] --> B["✂️ 날짜 기준 시간순 분할<br/>Train · Val · Test"]
  B --> C["거래 특성 · 과거 이력 · 관계 통계"]
  B --> D["계좌 그래프"]
  C --> E["LightGBM · MLP · Residual MLP"]
  D --> G["그래프 딥러닝 후보"]
  E --> F["공통 평가<br/>AP · 일별 Recall@K"]
  G --> F
  F --> H["시연용 모델 점수 전달<br/>tx_id · day · score · rank_in_day · model_run_id"]
```

## 🧪 비교 실험

| 모델 후보 | 비교하는 정보 |
| --- | --- |
| LightGBM | 거래 특성 / 과거 이력 추가 / 계좌 관계 추가 |
| MLP · Residual MLP | 거래 특성과 이력·관계 통계 |
| MEGA-PNA-lite 등 그래프 딥러닝 후보 | 거래 방향·계좌 관계·시간 정보 |

## BE에 전달하는 파일

- 모델 점수 `scores_<model_run_id>.parquet` — `tx_id`, `day`, 원점수 `score`, `rank_in_day`, `model_run_id`
- 모의 규칙 결과 `rule_hits_v<번호>.parquet` — `tx_id`, `rule_id`, `reason_text`
- 재생 거래와 점수 파일은 같은 `tx_id`를 사용합니다. 정답 라벨·분할·패턴/그룹 ID는 BE 서빙 파일에서 제외합니다.

[BE 데이터 계약](https://github.com/WhiteEye-DL/WhiteEye-DL_BE/blob/main/docs/API.md)

## 📏 공통 규칙

| | |
|---|---|
| 🗂️ **같은 기준** | 모든 모델은 같은 데이터 버전 · 같은 시간순 분할 · 같은 `evaluate.py`로 잽니다 |
| ⏳ **누수 금지** | 예측 시점 이전 거래만 그래프 · 특성에 넣어요. 정규화 · 재표본화도 Train 기준 |
| 🎯 **지표** | 양성이 약 0.1%라 정확도는 안 써요 — **평균 정밀도(AP) · 일별 Recall@K**가 주 지표이며 Precision@K와 FPR을 함께 봅니다 |
| 🔒 **검증·평가 분리** | 후보는 Val에서 비교합니다. 기존 Test 예비 결과는 탐색적으로 표시합니다 |
| 🔢 **EXP 번호** | 실험 한 건 = [실험 기록표](experiments/README.md) 한 줄. 브랜치 · PR · 슬랙에 같은 번호 |

## 📁 구조

```text
data/            원본 · 중간 · 가공 데이터 (커밋 안 함, 폴더만 유지)
  raw/ interim/ processed/
src/whiteeye/
  data/          정제 · 시간순 분할 · 그래프 구성
  baselines/     규칙 · LightGBM · MLP · 그래프 통계
  models/        그래프 모델
  evaluate.py    공통 평가 코드 (하나만)
configs/         실험 설정
experiments/     실험 기록표 (EXP- 번호)
notebooks/       EDA · 실험 노트북
models/          학습된 모델 (커밋 안 함)
tests/           테스트
```

## 📊 데이터

| 데이터 | 우선순위 | 비고 |
|---|:---:|---|
| IBM AMLworld HI-Small | **메인** | 합성 거래 약 508만 건, 거래별 `Is Laundering` 라벨 |
| AI Hub 금융 이상거래 | 보조 | 신청 · 이용 조건 확인 필요 |
| IBM AMLSim | 심화 | 시뮬레이터 |
| Elliptic2 | 선택 | 비트코인, 별도 실험만 |

> 원본 데이터는 **커밋하지 않아요.** `data/raw/`에 받아 두고 공유는 팀 드라이브로 합니다.

## 🚀 시작하기

```bash
git clone https://github.com/WhiteEye-DL/WhiteEye-DL_AI.git
cd WhiteEye-DL_AI
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

> 공통 실험 환경과 GPU 실행 방법은 [공통 데이터·평가기 사용법](https://github.com/WhiteEye-DL/WhiteEye-DL_AI/blob/feat/common-data-eval/docs/common_data_eval.md)을 확인하세요.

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
