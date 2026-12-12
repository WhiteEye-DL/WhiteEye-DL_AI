import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import average_precision_score

P = Path(__file__).resolve().parents[1] / "scripts/bank070"
sys.path.insert(0, str(P))
spec = importlib.util.spec_from_file_location("compare_dl", P / "compare_dl.py")
cd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cd)


def test_weighted_ap_matches_sklearn_with_ties_and_weights():
    r = np.random.default_rng(0)
    for _ in range(20):
        y, s = (r.random(200) < 0.1).astype(int), r.integers(0, 15, 200) / 7
        y[0] = 1
        w = r.integers(0, 4, 200).astype(float)
        w[0] = 1
        assert cd.WeightedAP(y, s)(np.ones(200)) == pytest.approx(average_precision_score(y, s))
        assert cd.WeightedAP(y, s)(w) == pytest.approx(average_precision_score(y, s, sample_weight=w))


def test_top_k_splits_ties_evenly_and_holm():
    p = cd.top_k(np.array([0.9, 0.5, 0.5, 0.5, 0.2]), np.full(5, 6), 2)
    assert p.tolist() == pytest.approx([1, 1 / 3, 1 / 3, 1 / 3, 0])
    assert cd.holm(np.array([0.01, 0.04, 0.03])).tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_compare_finds_planted_difference_and_requires_final_scoring(tmp_path):
    r, n = np.random.default_rng(1), 3000
    day = np.repeat([5, 6, 7], n // 3)
    y = (r.random(n) < 0.03).astype(int)
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"data_version": "v", "bank_id": "070"}), "utf-8")
    pl.DataFrame({"tx_id": np.arange(n), "day": day}).write_parquet(data / "edges.parquet")
    pl.DataFrame({"tx_id": np.arange(n), "is_laundering": y}).write_parquet(data / "labels.parquet")
    for m, sig in (("gine_tx", 2.5), ("gine_tx__nomsg", 0.0)):
        for sd in (42, 43):
            d = out / "v" / "x" / f"{m}_s{sd}"
            d.mkdir(parents=True)
            pl.DataFrame({"tx_id": np.arange(n), "score": r.normal(size=n) + sig * y}).write_parquet(d / "scores.parquet")
            (d / "DONE").touch()
    t, c = cd.compare(data, out, False, reps=200)
    row = c.row(0, named=True)
    assert c.height == 1 and row["a"] == "gine_tx" and row["lo"] > 0 and row["p_holm"] < 0.05 and row["seed_ranges_apart"]
    assert t.filter(pl.col("run") == "gine_tx")["hits50"][0] > t.filter(pl.col("run") == "gine_tx__nomsg")["hits50"][0]
    with pytest.raises(SystemExit):
        cd.compare(data, out, True, reps=10)
