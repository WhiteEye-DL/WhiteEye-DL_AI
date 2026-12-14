"""merge_fit.py 시험(합성 결과 파일, 학습 없음)."""
from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
import yaml
from test_bank070_dl import ROOT, _load, make_data
from whiteeye.dl070.data import load_bank070

M = _load("merge_fit")
FIT, BASE = "HI-Small-012A-wk1212-fit", "HI-Small-012A-wk1212-base"


@pytest.fixture
def box(tmp_path, monkeypatch):
    for m in (M, M.compare_lab):                           # 합성 자료는 실제 은행의 양성 수와 다르다
        monkeypatch.setattr(m, "load_bank070", lambda p: load_bank070(p, False))
    for n, v, days in (("fit", FIT, [1, 2]), ("base", BASE, [1, 4])):
        f = make_data(tmp_path / n, n_per_day=120, bank="012") / "manifest.json"
        f.write_text(json.dumps({"data_version": v, "bank_id": "012", "fit_scope": {"fit_days": days}}), "utf-8")
    D = load_bank070(tmp_path / "base", False)

    def put(name, ap, version, d, s, **more):
        f = tmp_path / "out" / version / name / f"s{s}_d{d}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        m, rng = D.day == d, np.random.default_rng(s)
        hist = [{"step": k, "val_ap": ap, "train_ap": .9} for k in range(100, 3001, 100)]
        f.write_text(json.dumps({"seed": s, "val_day": d, "ap": ap, "train_ap": .5, "data_version": version, "config": {"n": name}, "history": hist, "heads": [hist], **more}), "utf-8")
        pl.DataFrame({"tx_id": D.tx_id[m], "score": rng.normal(size=m.sum()) + ap * 5 * (D.y[m] == 1)}).write_parquet(f.with_suffix(".parquet"))

    def both(name, ap, seeds=range(42, 47), **more):
        for s in seeds:
            for d in (3, 4, 5):
                put(name, ap, FIT if d < 5 else BASE, d, s, **more)
    return tmp_path, put, both, ["--out", str(tmp_path / "out"), "--fit-data", str(tmp_path / "fit"), "--base-data", str(tmp_path / "base"), "--boot", "50"]


def test_merges_by_day_and_judges_only_complete_sets(box, capsys):
    tmp, put, both, args = box
    for n, v in {"s1_mlp": .01, "q0_old": .02, "q1_long": .3, "w0_nbr": .3, "w2_minute": .5, "aug_none": .4, "aug_replicate": .45}.items():
        both(n, v)
    both("aug_weighted", .6, range(42, 45))
    put("w2_minute", .0, BASE, 3, 42)                      # 예전 입력의 9/4 결과는 읽지 않는다
    assert M.main(args) == 0
    d = pl.read_csv(tmp / "out/merged_fit/pairs_012.csv")
    r = {(x["x"], x["base"]): x for x in d.iter_rows(named=True)}
    assert r["w2_minute", "w0_nbr"]["diff"] == pytest.approx(.2) and r["w2_minute", "w0_nbr"]["final"] == "지지"
    assert r["aug_weighted", "aug_none"]["final"] == "미완" and not r["w2_minute", "w0_nbr"]["holm_final"]       # t_nbr 짝이 아직 없다
    s = json.loads((tmp / "out/merged_fit/split14_012.json").read_text("utf-8"))["runs"]
    assert s["q1_long"]["verdict"] == "찾음" and s["q0_old"]["verdict"] == "못 찾음" and "q2_noweek" not in s
    j = json.loads((tmp / "out/merged_fit/merge_fit.json").read_text("utf-8"))
    assert j["runs"]["w2_minute"] == 15 and j["enough_training"]["enough"] is True
    assert "t_nbr_minute - t_nbr_day: 미완" in capsys.readouterr().out
    assert M.main(args) == 0                               # 다시 실행해도 된다


def test_refuses_mixed_settings_and_late_fit(box):
    tmp, put, both, args = box
    both("w0_nbr", .3)
    put("w0_nbr", .3, BASE, 5, 42, config={"n": "다른 설정"})
    with pytest.raises(SystemExit, match="설정이 다름"):
        M.main(args)
    with pytest.raises(SystemExit, match="앞서지 않음"):
        M.main([x.replace(str(tmp / "fit"), str(tmp / "base")) for x in args])


def test_fit_queue_covers_the_comparisons():
    """다시 돌리는 대기열(9/4 · 9/5)이 요약에 필요한 조건을 모두 담고 있는지."""
    steps = yaml.safe_load((ROOT / "configs/queue_1214_fit.yaml").read_text("utf-8"))["steps"]
    early = {r for st in steps if "3" in map(str, st["args"]) for r in st["runs"]}
    pairs = yaml.safe_load((ROOT / "configs/dl_lab_pairs.yaml").read_text("utf-8"))
    for k in ("E13a_무증강", "E13b_생성품질", "E13c_대조", "E04_시간범위", "E04_참고", "E16_PNA"):
        assert {x for p in pairs[k] for x in p} <= early, k
