# 연구 결과 파일 예시와 전달 안내 (임시)

공통 명세 v0.6의 연구 결과 3종(`metrics` · `case_comparison` · `manifest`)을 화면과 API에서 미리 써 볼 수 있게 만든 예시입니다. **fixture 숫자는 모두 가짜**라 캡처나 발표에 쓰지 않습니다.

| 파일 | 내용 |
|---|---|
| `fixtures/` | A 예비 · A 미실행 · B1 미실행 · C-ref 참고, 네 묶음 |
| `prelim_070/` | **실제 예비 결과**(12/12, LightGBM 시드 42, 9/7~8, A와 B1). 아래 주의 참고 |
| `schemas/` | 공통 명세 저장소 `docs/common-spec`의 사본(기준은 명세 저장소) |
| `contract_check.py` | 묶음 검사: `python docs/result_contract/contract_check.py docs/result_contract/fixtures` |
| `export_results.py` | `(tx_id, score)`에서 결과 3종을 만드는 코드 |
| `be_tests/` | BE 070 빌드가 지켜야 할 조건 테스트(BE `tests/`에 복사해 사용) |
| `handoff_이성진.md` · `handoff_김성진.md` | 할 일과 주의점 |

## `prelim_070/`을 쓸 때

- 공식 전처리 · 모델이 확정되기 전의 값이라 화면에 **「예비」**를 붙인다. 공식 결과가 오면 폴더만 바꾼다.
- 하루 500건 기준 적중은 A 3건, B1 0건(양성 133건)이지만 무작위로 골라도 0~4건이 나온다. **A가 B1보다 낫다거나 공유 통계가 해롭다고 쓰지 않는다.** 시드 3개를 함께 보아도 둘의 차이를 확인하지 못했다.
- 정답 라벨은 들어 있지 않다. `case_comparison`은 A · B1의 시드별 상위 500건을 합친 같은 거래 3,437건이다.

## BE 070 빌드 입력 만들기

원본 CSV에서 070이 보낸 · 받은 거래만 골라 BE `prepare_model_sample`이 바로 읽는 폴더를 만듭니다. 점수는 9/7~8만 들어가고 순위는 070 안에서 1부터 다시 매깁니다. 아래 예시는 점수 대신 금액 순서를 쓰므로 **화면 연결 시험용이며 모델 결과가 아닙니다.** 결과 폴더는 커밋하지 않습니다.

```bash
python scripts/bank070/make_be_input.py --raw <HI-Small_Trans.csv> --out outputs/be_input_070_demo --demo-score amount
```

모델 점수가 생기면 `--demo-score amount` 대신 `--scores <tx_id · score parquet> --model-run-id <이름> --model-name "<화면 이름>"`을 씁니다. BE 쪽 명령은 `handoff_이성진.md`에 있습니다.
