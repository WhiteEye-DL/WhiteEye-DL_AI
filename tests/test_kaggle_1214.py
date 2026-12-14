"""Kaggle 실행기 시험(합성 자료, CPU): 원본 확인, 은행 ID 문자열, 시간 제한 뒤 이어 하기."""
from __future__ import annotations

import json
import shutil

import polars as pl
import pytest
import yaml

pytest.importorskip("torch")
from test_bank070_dl import ROOT, _load, make_data  # noqa: E402

from whiteeye.utils import sha256_file  # noqa: E402

K = _load("kaggle_1214")
CFG = yaml.safe_load((ROOT / "configs/kaggle_1214.yaml").read_text("utf-8"))


@pytest.fixture
def box(tmp_path, monkeypatch):
    for k, d in (("WK_INPUT", "in"), ("WK_WORK", "wk"), ("WK_OUT", "out")):
        (tmp_path / d).mkdir()
        monkeypatch.setenv(k, str(tmp_path / d))
    return tmp_path


def _csv(p):
    rows = ["2022/09/02 00:01,012,A,0012,B,1.0,US Dollar,1.0,US Dollar,ACH,1", "2022/09/02 00:02,12,A,012,B,1.0,US Dollar,1.0,US Dollar,ACH,0",
            "2022/09/03 00:02,0012,A,0012,B,1.0,US Dollar,1.0,US Dollar,ACH,0", "2022/09/03 00:02,012,A,012,B,1.0,US Dollar,1.0,US Dollar,ACH,0"]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(",".join(CFG["header"]) + "\n" + "\n".join(rows) + "\n", "utf-8")


def test_ids_are_counted_as_raw_text(tmp_path):
    _csv(tmp_path / "x.csv")
    n, head, c = K.count_ids(tmp_path / "x.csv", ["012", "0012", "12"])
    assert n == 4 and head == CFG["header"]
    assert c == {"012": {"1": [2, 1], "2": [1, 0]}, "0012": {"1": [1, 1], "2": [1, 0]}, "12": {"1": [1, 0]}}


def test_raw_stage_links_only_the_transaction_file(box, monkeypatch):
    f = box / "in/datasets/x/HI-Small_Trans.csv"
    _csv(f)
    (f.parent / "HI-Small_accounts.csv").write_text("x", "utf-8")
    with pytest.raises(SystemExit, match="원본이 다름"):
        K.raw(CFG)
    monkeypatch.setattr(type(f), "symlink_to", lambda self, to: shutil.copyfile(to, self))        # Windows 는 바로가기에 권한이 필요하다
    K.raw({**CFG, "raw_sha256": sha256_file(f), "rows": 4})
    assert [p.name for p in (box / "wk/raw").iterdir()] == ["HI-Small_Trans.csv"]


def test_queue_stops_at_the_time_limit_and_resumes_from_the_zip(box, monkeypatch):
    make_data(box / "wk/wk1212_012A", n_per_day=120, bank="012")
    q = {"steps": [{"name": "one", "script": "run_lab.py", "args": ["--groups", "ref", "--only", "mlp_tx", "--set", "steps=4", "n_eval=2", "--device", "cpu"], "runs": ["mlp_tx"]}]}
    (box / "q.yaml").write_text(yaml.safe_dump(q), "utf-8")
    cfg = {"queues": [{"tag": "_012", "bank": "012", "file": str(box / "q.yaml")}], "extra_queue": ["--allow-cpu", "--extra", "no-count-check"]}
    live = box / "wk/L02_kaggle"
    assert not K.queues(cfg, 0.0001, None, poll=1)                # 바로 시간이 끝남
    assert (box / "out/L02_kaggle.zip").exists() and json.loads((live / "session.json").read_text("utf-8"))["queues"] == {"_012": "시간이 되어 멈춤"}
    d = live / "syn-012/mlp_tx"
    d.mkdir(parents=True)
    (d / "s42_d5.json").write_text('{"ap": 0.1', "utf-8")         # 쓰다가 끊긴 파일
    K.pack()
    shutil.copytree(box / "out", box / "in/prev")
    shutil.rmtree(live)
    K.restore(cfg)
    assert (live / "session.json").exists() and not (d / "s42_d5.json").exists()
    assert K.queues(cfg, 1, None, poll=2)
    runs = list(live.glob("syn-012/mlp_tx/s*_d*.json"))
    assert len(runs) == 15 and all(pl.read_parquet(p.with_suffix(".parquet")).height for p in runs)


def test_config_matches_the_queue_files():
    lab = yaml.safe_load((ROOT / "configs/dl_lab.yaml").read_text("utf-8"))
    names = {n for g in lab["groups"].values() for n in g}
    assert {q["bank"] for q in CFG["queues"]} == set(CFG["banks"]) <= set(lab["seeds"])
    for q in CFG["queues"]:
        steps = yaml.safe_load((ROOT / q["file"]).read_text("utf-8"))["steps"]
        for s in steps:
            assert all(r in names or r.startswith("aug_") for r in s["runs"])
            if s["script"] == "run_lab.py" and s["runs"]:
                assert s["args"][s["args"].index("--only") + 1:] == s["runs"]
