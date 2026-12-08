<div align="center">

# 🧪 WhiteEye-DL_AI

**데이터 검증 · 그래프 구축 · 기준 모델과 GNN 비교 실험**

![기간](https://img.shields.io/badge/%EA%B8%B0%EA%B0%84-2026.12.08%20~%2012.18-0A0A0A?style=flat-square) ![역할](https://img.shields.io/badge/%EB%8B%B4%EB%8B%B9-%EB%8D%B0%EC%9D%B4%ED%84%B0%20%C2%B7%20%EA%B8%B0%EC%A4%80%EB%AA%A8%EB%8D%B8%20%C2%B7%20GNN%20%C2%B7%20%EC%8B%9C%EA%B0%84%EB%AA%A8%EB%8D%B8%20%C2%B7%20XAI-FF5A4E?style=flat-square) ![branch](https://img.shields.io/badge/PR-main%20%E2%86%90%20feat%2F%20exp%2F-6B6B6B?style=flat-square)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![PyG](https://img.shields.io/badge/PyTorch%20Geometric-3C2179?style=flat-square&logo=pyg&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-2E7D32?style=flat-square) ![Polars](https://img.shields.io/badge/Polars-CD792C?style=flat-square&logo=polars&logoColor=white)

[모니터링 화면](https://whiteeye-six.vercel.app/) · [프로젝트 안내](https://whiteeye-dl.github.io/) · [조직](https://github.com/WhiteEye-DL) · [BE](https://github.com/WhiteEye-DL/WhiteEye-DL_BE) · [FE](https://github.com/WhiteEye-DL/WhiteEye-DL_FE) · [실험 기록표](experiments/README.md)

</div>

---

> **핵심 질문** — 같은 수의 거래를 검토할 때, 그래프 딥러닝은 그래프 통계를 넣은 머신러닝보다 더 많은 자금세탁 거래를 찾아낼까?

## 🔁 흐름

```mermaid
flowchart LR
  A["💳 원본 CSV<br/>HI-Small 약 508만 건"] --> B["✂️ 시간순 분할<br/>Train 60 · Val 20 · Test 20"]
  B --> C["🕸️ 그래프 구성<br/>계좌 = 노드 · 거래 = 간선"]
  C --> D["🧱 기준선<br/>규칙 · LightGBM · 그래프 통계"]
  C --> E["🧠 GNN<br/>GraphSAGE · GAT · Temporal"]
  D --> F["📏 evaluate.py<br/>PR-AUC · Recall@K"]
  E --> F
  F --> G["📤 BE로 넘기기<br/>risk_score · evidence_edges"]
```

## 🧪 비교 실험 사다리

딥러닝이 정말 필요한지, 기준선부터 한 칸씩 올라가며 확인해요.

| 단계 | 모델 | 쓰는 정보 | 담당 |
|:---:|---|---|---|
| 0 | 규칙 기반 | 사전 정의 거래 규칙 | 기준모델·평가 |
| 1 | LightGBM · MLP | 거래 특성 + 과거 계좌 이력 | 기준모델·평가 |
| 2 | **LightGBM + 그래프 통계** | 이력 + 차수 · 주변 집계 — *GNN이 꼭 이겨야 하는 상대* | 기준모델·평가 · 데이터 |
| 3 | GraphSAGE · GAT | 계좌 · 거래 속성 + 주변 관계 | GNN |
| 4 | Temporal GNN *(심화)* | 거래 순서 + 관계의 시간 변화 | 시간모델 |

> GNN이 기준선보다 낫지 않으면 그대로 보고합니다. 서비스에는 더 나은 모델을 씁니다.

## 📏 공통 규칙

| | |
|---|---|
| 🗂️ **같은 기준** | 모든 모델은 같은 데이터 버전 · 같은 시간순 분할 · 같은 `evaluate.py`로 잽니다 |
| ⏳ **누수 금지** | 예측 시점 이전 거래만 그래프 · 특성에 넣어요. 정규화 · 재표본화도 Train 기준 |
| 🎯 **지표** | 양성이 약 0.1%라 정확도는 안 써요 — **PR-AUC · Recall@K** 주, Precision@K · FPR 보조 |
| 🔒 **Test는 한 번** | 임계값은 Val에서 고르고, Test는 마지막에 한 번만 |
| 🔢 **EXP 번호** | 실험 한 건 = [실험 기록표](experiments/README.md) 한 줄. 브랜치 · PR · 슬랙에 같은 번호 |

## 📁 구조

```text
data/            원본 · 중간 · 가공 데이터 (커밋 안 함, 폴더만 유지)
  raw/ interim/ processed/
src/whiteeye/
  data/          정제 · 시간순 분할 · 그래프 구성
  baselines/     규칙 · LightGBM · MLP · 그래프 통계
  models/        GraphSAGE · GAT · Temporal GNN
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

> 라이브러리 버전은 첫 회의에서 GPU 환경(Colab 등)에 맞춰 고정합니다.

## 🌿 브랜치 · PR

```text
main ←  feat/gnn-graphsage   기능
     ←  exp/EXP-12-sage-k10  실험
     ←  fix/ · docs/ · refactor/ · data/
```

- 브랜치는 **`main` 하나**만 둬요. 작업 브랜치를 `main`에서 따서 **PR로** 합쳐요 (직접 push 막힘, 승인은 필요 없음).
- 브랜치 앞부분대로 PR 라벨이 자동으로 붙어요 (`feat` → enhancement, `exp` → experiment …).
- PR 제목은 **`[종류/이름] 내용`** — 예: `[exp/seongjin] EXP-12 GraphSAGE 이웃 샘플링`
- 커밋 예: `exp: EXP-12 GraphSAGE 이웃 샘플링 [10,5]`
- 전체 규칙: [GitHub 컨벤션](https://github.com/WhiteEye-DL/.github/blob/main/CONTRIBUTING.md)

<div align="center">
<sub>🐦‍⬛ 흰 눈은 먼저 알아챕니다 · WhiteEye-DL · iM Digital Banker Academy 딥러닝 프로젝트</sub>
</div>
