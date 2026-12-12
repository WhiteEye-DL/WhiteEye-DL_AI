"""외부 점수 재채점: 문자열 tx_id 허용, 동점 기대 적중, 후보가 다르면 멈춤."""
import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "bank070"))
from score_external import rescore  # noqa: E402


def _cand(n=1200):
    return pl.DataFrame({"tx_id": list(range(2 * n)), "day": [6] * n + [7] * n, "is_laundering": [int(i % n < 12) for i in range(2 * n)]},
                        schema_overrides={"day": pl.Int32})


def test_string_ids_and_perfect_score():
    c = _cand()
    s = c.select(pl.col("tx_id").cast(pl.String), (pl.col("is_laundering") * 1.0 - pl.col("tx_id") * 1e-9).alias("score"))
    r = rescore(c, s, bank="070", name="x").filter((pl.col("day") == "all") & (pl.col("k") == 50)).row(0, named=True)
    assert r["n_tp"] == 24 and r["hits_random_tie"] == pytest.approx(24) and r["ap"] == pytest.approx(1.0)


def test_constant_score_reports_random_tie_expectation():
    c = _cand()
    with pytest.warns(UserWarning):
        r = rescore(c, c.select("tx_id", pl.lit(0.5).alias("score")), bank="070", name="x")
    r = r.filter((pl.col("day") == "all") & (pl.col("k") == 100)).row(0, named=True)
    assert r["n_tp"] == 24 and r["hits_random_tie"] == pytest.approx(2.0)


def test_missing_candidate_stops():
    c = _cand()
    with pytest.raises(ValueError):
        rescore(c, c.select("tx_id", pl.lit(0.5).alias("score")).head(100), bank="070", name="x")
