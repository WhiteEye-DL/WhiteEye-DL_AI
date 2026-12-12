# 연구 결과 파일 예시와 전달 안내 (임시)

공통 명세 v0.6의 연구 결과 3종(`metrics` · `case_comparison` · `manifest`)을 화면과 API에서 미리 써 볼 수 있게 만든 예시입니다. **fixture 숫자는 모두 가짜**라 캡처나 발표에 쓰지 않습니다.

| 파일 | 내용 |
|---|---|
| `fixtures/` | A 예비 · A 미실행 · B1 미실행 · C-ref 참고, 네 묶음 |
| `schemas/` | 공통 명세 저장소 `docs/common-spec`의 사본(기준은 명세 저장소) |
| `contract_check.py` | 묶음 검사: `python docs/result_contract/contract_check.py docs/result_contract/fixtures` |
| `export_results.py` | `(tx_id, score)`에서 결과 3종을 만드는 코드 |
| `be_tests/` | BE 070 빌드가 지켜야 할 조건 테스트(BE `tests/`에 복사해 사용) |
| `handoff_이성진.md` · `handoff_김성진.md` | 할 일과 주의점 |
