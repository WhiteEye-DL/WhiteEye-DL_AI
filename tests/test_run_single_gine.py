"""개별 GINe 실행기: 한 은행의 행만 학습에 들어가는지, 갱신 수가 맞는지. 작성자 코드가 있는 PC 에서만 합성 자료로 끝까지 돌린다."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
from test_bank070_dl import _load  # noqa: E402

S = _load("run_single_gine")
STUDY = Path(os.environ.get("WHITEEYE_JJM_STUDY", "C:/WhiteEye-DL/docs/02_research/team_inputs/2026-12-14_전종문_all_bank_lightgbm/code/study"))


def test_cycle_gives_exact_update_count():
    seen = []
    one = lambda e: (seen.append(e) or iter([(1, e), (2, e), (3, e)]))  # noqa: E731
    assert len(list(S.cycle(one, 0, 0))) == 3 and len(list(S.cycle(one, 1, 7))) == 7
    assert len(set(seen[1:])) == 3                          # 되풀이마다 다른 순서


def test_single_bank_keeps_only_that_bank():
    class D:
        a = {"view": np.array([0, 1, 0, 1, 1]), "y": np.array([1, 0, 0, 1, 0])}
        manifest = {"target_codes": {"012": 1}, "audit": {"train_unique": 5, "train_positive_unique": 2, "x": 1}, "data_id": "d"}
        train_by_day = {1: np.array([0, 1]), 2: np.array([2, 3, 4])}
        targets = {"012": {"dev": np.array([9]), "compare": np.array([8])}}
    d = S.single_bank(D(), "012")
    assert d.train.tolist() == [1, 3, 4] and d.manifest["audit"] == {"train_unique": 3, "train_positive_unique": 1, "x": 1}
    assert d.targets == {"012": {"dev": d.targets["012"]["dev"]}} and D.manifest["audit"]["train_unique"] == 5      # 9/7~8 은 대상에서 빠지고 원본은 그대로


@pytest.mark.skipif(not (STUDY / "whiteeye_all_bank/run.py").exists(), reason="작성자 코드가 없음")
def test_end_to_end_on_author_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.syspath_prepend(str(STUDY))
    import importlib.util
    spec = importlib.util.spec_from_file_location("jjm_smoke", STUDY / "tests/test_smoke.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    raw, gt, gv = m.fixture(tmp_path)
    args = ["--study", str(STUDY), "--inputs", str(tmp_path), "--raw", str(raw), "--cache", str(tmp_path / "c"), "--local", str(tmp_path / "l"),
            "--out", str(tmp_path / "o"), "--bank", "012", "--seeds", "42", "--batch", "16", "--fanout", "4", "2", "--epochs", "2", "--k", "5", "--device", "cpu"]
    with pytest.raises(SystemExit):
        S.main(args)                                        # 캐시가 없으면 멋대로 만들지 않는다
    assert S.main([*args, "--build-cache", "--updates-per-epoch", "15"]) == 0
    r = json.loads(next((tmp_path / "o").rglob("result_0906.json")).read_text("utf-8"))
    assert r["updates_run"] == 15 * 2 and r["config"]["one_round"] < 15 and 0 <= r["AP"] <= 1
    assert S.main([*args, "--updates-per-epoch", "15"]) == 0                                              # 끝난 실행은 건너뜀
