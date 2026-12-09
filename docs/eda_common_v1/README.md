# 공통 데이터 독립 EDA · D07 전처리 점검 (common_v1, 12/9)

공통 데이터 `HI-Small-892825fe-bdbf752d`로 다시 계산한 EDA와 전종문 D07 전처리 점검 결과입니다. 원본 데이터 · Parquet은 넣지 않았습니다(재현 명령만).

| 파일 | 내용 |
|---|---|
| [D07_전처리_적절성_평가.md](D07_전처리_적절성_평가.md) | **결론** · 코드 검증 · EDA 대조 · 전처리 방법별 적절성 표 · 빠진 특성 · 단계 실험 · 4분류 |
| [d07_feature_verdict.md](d07_feature_verdict.md) | 추가 특성 44개 판정표(0 비율 · 단변량 AUC · 날짜 이동 · 이유) |
| `d07_feature_check.json` | 44개 특성 재계산 수치, 상관 0.9 이상 쌍 |
| `eda_summary.json` | 독립 EDA 전체 수치(불균형 · 금액 · 통화 · 지급 방식 · 시간대 · 이력 · 반복 쌍 · 방향 · 허브 · 분산/집중 · 같은 분 · 당일 이력) |
| `fig_amount_log.png` · `fig_payment_format.png` · `fig_history_fan.png` · `fig_degree.png` | 핵심 그림 |
| `scripts/eda_common_v1.py` · `scripts/check_d07_features.py` · `scripts/d07_feature_verdict.py` | 실행 코드 |

## 구간 규칙

- 9/1 이력 전용 · 9/2~5 학습(전처리 판단 근거) · 9/6 내부 검증(따로 집계) · 9/7~8 Val과 9/9~10 Test는 라벨을 보지 않음.
- '이전 거래'는 대상 시각보다 엄격히 이전(같은 분 제외).
- 데이터 전체 소개(Test 포함)는 `eda_summary.json`의 `overall`에만 있고 전처리 판단에 쓰지 않음.

## 주요 수치 (학습 9/2~5, 1,651,911건 · 양성 1,677)

| 항목 | 값 |
|---|---|
| 양성률 | 0.1015% (음성/양성 984) · 9/1 0.029% · 9/6 0.110% |
| 양성 중 ACH | 1,423 (84.85%), ACH 양성률 0.65% · Wire 양성 0 |
| 공식 패턴 연결 양성 | 897 (53.49%) — 전종문 집계와 같음 |
| 금액(USD) 왜도 | 원값 300.9 → log1p 0.61, 최대 = p99의 2,920배, 결측 0 |
| 통화가 다른 거래 | 1.56%, 양성 0 |
| 처음 거래하는 계좌 쌍 | 양성의 97.7% (음성 88.2%) |
| 송신 계좌 24h 내 송신 0건 | 양성률 0.31% (기준 3배), 양성의 48.6% |
| 송신 계좌 직전 송신 간격 중앙값 | 양성 977~1,156분 vs 음성 15~17분 |
| 대형 허브(9/1~5 1,000건 이상) | 15개, 송신 허브 거래가 양성의 13.6% |
| 같은 날 앞선 송신이 있는 거래 | 69.3% (양성 36.6%) — 전날 기준 그래프에서 빠지는 정보 |
| 같은 분 다건 송신 | 학습의 15.4%, 양성률 0.31% |

## 실행

```bash
python -X utf8 scripts/eda_common_v1.py --data <공통 패키지 폴더> --out docs/eda_common_v1
python -I -X utf8 scripts/check_d07_features.py --d07 <전종문 ZIP의 whiteeye/scripts> --data <공통 패키지 폴더> --out docs/eda_common_v1
python -X utf8 scripts/d07_feature_verdict.py docs/eda_common_v1/d07_feature_check.json docs/eda_common_v1/d07_feature_verdict.md
```
