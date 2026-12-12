"""화면 · API 개발용 가짜 묶음 4세트를 fixtures/ 에 만든다. 실제 결과가 아니다.

  python make_fixtures.py        (다시 돌려도 같은 파일이 나온다)

가짜임을 알아보는 표시: run_id 에 FIXTURE, notes 가 FIXTURE 로 시작, 파일 이름 fixture_*, 하루 후보 1,500건(실제 070 은
49,726건), tx_id 9억번대(원본은 약 508만 행까지). 수치는 난수 후보를 공통 평가기로 잰 값이라 서로 앞뒤가 맞는다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from contract_check import PARTS
from export_results import export, write_json

HERE = Path(__file__).resolve().parent
NOTE = "FIXTURE — 화면 · API 개발용 가짜 값. 실제 실험 결과가 아님"
N_DAY, BASE = 1500, 900_000_000


def candidates(seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = 2 * N_DAY
    y = np.zeros(n, np.int8)
    for d in range(2):
        y[d * N_DAY + rng.choice(N_DAY, 20, replace=False)] = 1
    return pl.DataFrame({"tx_id": np.arange(BASE, BASE + n), "day": np.repeat([6, 7], N_DAY), "is_laundering": y}).with_columns(
        pl.lit(None, pl.Int64).alias("pattern_id"))                  # 070 처럼 패턴 그룹 없음 → 0 → 발견률 N/A


def manifest(name: str, scenario: str, model_id: str, status: str, **kw) -> dict:
    m = {"run_id": f"FIXTURE-{name}", "bank_id": "070", "scenario": scenario, "model_id": model_id,
         "data_version": "FIXTURE-synthetic", "split_version": "common_v1", "model_version": "FIXTURE-s42",
         "feature_set": "FIXTURE", "seeds": [42] if status != "not_run" else [],
         "training_scope": "070 A 9/2~5 (가짜)", "evaluation_scope": "070 관여 9/7~8 (가짜 후보 하루 1,500건)",
         "status": status, "created_at": "2026-12-12T12:00:00+09:00", "notes": NOTE}
    return {**m, **kw}


def runs(cand: pl.DataFrame, seed: int = 11) -> list[dict]:
    rng = np.random.default_rng(seed)
    noise = lambda lift: np.round(rng.normal(0, 1, cand.height) + lift * cand["is_laundering"].to_numpy(), 6)  # noqa: E731
    score = lambda lift: cand.select("tx_id").with_columns(pl.Series("score", noise(lift)))  # noqa: E731
    cref = score(0.4)
    # C-ref 의 전체 순위용: 후보 밖 거래 9,000건을 더한 하루 6,000건
    other = pl.DataFrame({"tx_id": np.arange(BASE + 10_000, BASE + 19_000), "day": np.repeat([6, 7], 4500),
                          "score": np.round(rng.normal(1.0, 1, 9000), 6)})
    glob = pl.concat([cand.select("tx_id", "day").join(cref, on="tx_id"), other], how="vertical_relaxed")
    return [
        {"manifest": manifest("A-preliminary", "A", "E1-LightGBM", "preliminary"), "scores": score(1.5)},
        {"manifest": manifest("A-not-run", "A", "E3-GAT", "not_run"), "scores": None},
        {"manifest": manifest("B1-not-run", "B1", "E7-LightGBM+B1", "not_run",
                              training_scope="070 A + B1 통계 1열 9/2~5 (가짜)"), "scores": None},
        {"manifest": manifest("Cref-reference", "C-ref", "D03-LightGBM-relhist", "reference",
                              training_scope="기존 전체 시야(C-ref, 신규 학습 아님, 가짜)"),
         "scores": cref, "global_scores": glob,
         "score_source": {"data_version": "FIXTURE-synthetic", "score_as_of": "per_transaction_before_t"}},
    ]


def build() -> dict[str, dict]:
    cand = candidates()
    # 사례는 화면에 쓰기 좋게 모델마다 날짜별 상위 10건의 합집합 + 순위 밖 한 건만(K 칸도 10)
    return export(cand, runs(cand), None, case_k=10, tx_ids=[BASE + 1234], pattern_col="pattern_id")


def main() -> None:
    out = HERE / "fixtures"
    out.mkdir(exist_ok=True)
    for rid, b in build().items():
        stem = "fixture_" + rid.removeprefix("FIXTURE-").replace("-", "_")
        for part in PARTS:
            write_json(out / f"{stem}.{part}.json", b[part])
        print(stem, b["manifest"]["status"], len(b["metrics"]), len(b["case_comparison"]))


if __name__ == "__main__":
    main()
