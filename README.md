# WhiteEye-DL_AI

**시계열 그래프 딥러닝 기반 이상금융거래 탐지 및 심사 최적화 AI** — 데이터 검증, 그래프 구축, 기준 모델(규칙 · LightGBM · 그래프 통계)과 GNN 비교 실험을 하는 저장소입니다.

📅 **기간** 2026.12.8(화) ~ 12.18(금) · 마감 12/9 기획서 · 12/15 보고서 초안 · 12/18 최종 발표

> 같은 수의 거래를 검토할 때, 그래프 딥러닝은 그래프 통계를 포함한 기존 머신러닝보다 더 많은 자금세탁 라벨 거래를 찾아낼 수 있는가?

## 📁 구조

```
data/          원본·중간·가공 데이터 (커밋 안 함, 폴더만 유지)
notebooks/     EDA · 실험 노트북
src/whiteeye/  공통 코드
  data/        정제 · 시간순 분할 · 그래프 구성
  baselines/   규칙 · LightGBM · MLP · 그래프 통계
  models/      GraphSAGE · GAT · Temporal GNN
  evaluate.py  공통 평가 코드 (하나만)
configs/       실험 설정
experiments/   실험 기록표 (EXP- 번호)
models/        학습된 모델 (커밋 안 함)
tests/         테스트
```

## 📊 데이터

| 데이터 | 우선순위 | 비고 |
|---|---|---|
| IBM AMLworld HI-Small | 메인 | 합성 거래 약 508만 건, 거래별 `Is Laundering` 라벨 |
| AI Hub 금융 이상거래 | 보조 | 신청 · 이용 조건 확인 필요 |
| IBM AMLSim | 심화 | 시뮬레이터 |
| Elliptic2 | 선택 | 비트코인, 별도 실험만 |

원본 데이터는 **커밋하지 않습니다.** `data/raw/`에 받아 두고, 공유는 팀 드라이브로 합니다.

## 📏 공통 규칙

- 모든 모델은 **같은 데이터 버전 · 같은 시간순 분할 · 같은 평가 코드**로 잽니다.
- 예측 시점 이전에 관측된 거래만 그래프와 특성에 넣습니다 (미래 정보 누수 금지).
- 주 지표는 정확도가 아니라 **PR-AUC · Recall@K · Precision@K**입니다 (양성 약 0.1%).

## 🚀 시작하기

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 🌿 브랜치 · PR

`feat/` 기능, `exp/` 실험, `fix/` 버그, `docs/` 문서, `refactor/` 구조 정리, `data/` 데이터 처리 — 브랜치 이름대로 PR에 라벨이 자동으로 붙습니다.

`main`은 항상 돌아가는 상태, 작업은 `dev`로 PR을 보내 합칩니다 (리뷰 1명 이상).
