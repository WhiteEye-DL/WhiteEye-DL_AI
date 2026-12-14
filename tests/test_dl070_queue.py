"""12/14 대기열 · 증강 추가 기록 시험(합성 자료, CPU). 성능 확인이 아니다."""
from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl
import pytest
import yaml

torch = pytest.importorskip("torch")
from test_bank070_dl import ROOT, _load, make_data  # noqa: E402

from whiteeye.dl070 import lab as L  # noqa: E402
from whiteeye.utils import sha256_obj  # noqa: E402

AUG, RUN, Q = _load("run_lab_aug"), _load("run_lab"), _load("queue_lab")
SMALL = ["--steps", "20", "--every", "5", "--enc-steps", "6", "--gan-scale", "0.002", "--head-seeds", "2", "--seeds", "42", "--folds", "5",
         "--device", "cpu", "--no-count-check"]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return make_data(tmp_path_factory.mktemp("q") / "a", n_per_day=120, bank="012")


def test_e13_signature_is_unchanged():
    """토요일에 끝난 40개를 그대로 건너뛰려면 지문 재료가 같아야 한다."""
    assert AUG.ENC == dict(head="gnn", opt="adam", batch=None, pos_weight="ratio", enc="gine", target="tx_hist_rel")
    conf = {"head_seeds": 3, "mult": 9, "steps": 3000, "every": 100, "enc_steps": 800, "gan_scale": 1.0}
    got = sha256_obj({"conf": conf, "enc": AUG.ENC, "gan": AUG.GAN, "seed": 42, "day": 3, "data": "v"})[:12]
    assert got == "87e3cac2512f"


def test_aug_records_and_resume(data, tmp_path, capsys):
    """기록이 빠짐없이 남고, 인코더 임베딩이 이웃 변경에 반응하고, 따로 나눠 돌려도 GAN 2,000회 표본이 같다."""
    one, two = tmp_path / "one", tmp_path / "two"
    assert AUG.main(["--data", str(data), "--out", str(one), "--methods", "none", "weighted", "replicate", "gan2k", "gan6k", *SMALL]) == 0
    assert AUG.main(["--data", str(data), "--out", str(two), "--methods", "gan2k", *SMALL]) == 0
    R = {p.parent.name: json.loads(p.read_text("utf-8")) for p in one.rglob("s42_d5.json")}
    assert len(R) == 5
    s = [pl.read_parquet(next(o.rglob("aug_gan2k/*.parquet"))) for o in (one, two)]
    assert s[0].equals(s[1])
    n_pos = R["aug_none"]["n_pos_train"]
    for n, r in R.items():
        assert len(r["heads"]) == 2 and {"step", "val_ap", "train_ap", "nll_pos", "nll_neg"} <= set(r["heads"][0][0])
        assert min(r["nbr_response"].values()) > 0.01, r["nbr_response"]
        x = r["exposure"]                                   # 480행이라 배치 하나가 한 바퀴다
        assert x["real_pos_seen"] == n_pos * x["updates"] / x["updates_per_epoch"]
        assert x["new_pos_seen"] == r["n_new"] * x["updates"] / x["updates_per_epoch"]
        assert r["history"][-1]["val_ap"] == pytest.approx(np.mean([h[-1]["val_ap"] for h in r["heads"]]))
    assert R["aug_replicate"]["embed"]["new_unique_share"] <= 1 / 9 + 1e-9 and R["aug_gan6k"]["embed"]["new_unique_share"] > .9
    assert R["aug_weighted"]["pos_weight"] == 10 and R["aug_weighted"]["n_new"] == 0
    capsys.readouterr()
    assert AUG.main(["--data", str(data), "--out", str(one), "--methods", "none", *SMALL]) == 0      # 끝난 조건은 다시 돌리지 않는다
    assert ": AP" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        AUG.main(["--data", str(data), "--out", str(one), "--methods", "none", *SMALL, "--mult", "3"])


def test_neighbor_response_is_zero_without_messages(data):
    """이웃을 쓰지 않는 임베딩이면 0 이 나와야 위 시험이 의미가 있다. 그래프는 원래대로 돌아와야 한다."""
    D = L.load(data, False)
    c = {**L.BASE, "enc": "gine"}
    F = L.Feeder(D, c, torch.from_numpy(L.fold_matrix(D, "tx", (1, 2))), None, "cpu", 0)
    i = torch.from_numpy(np.flatnonzero(D.day == 5))
    before = F.graph(5)
    X = torch.randn(len(D.day), 4)
    r = AUG.neighbor_response(lambda d, ix: X[ix], F, 5, i, 0)
    assert r == {"blocked": 0.0, "rewired": 0.0} and all(a is b for a, b in zip(before, F.graph(5)))


def test_aug_failure_moves_on(data, tmp_path, monkeypatch, capsys):
    real = L.run_fold
    monkeypatch.setattr(AUG.L, "run_fold", lambda D, c, f, *a, **k: 1 / 0 if f == 3 else real(D, c, f, *a, **k))
    args = [x for x in SMALL]
    args[args.index("--folds") + 1:args.index("--folds") + 2] = ["3", "5"]
    assert AUG.main(["--data", str(data), "--out", str(tmp_path), "--methods", "none", *args]) == 1
    assert len(list(tmp_path.rglob("aug_none/*.json"))) == 1 and list(tmp_path.rglob("_failed/aug_s42_d3.txt"))


@pytest.mark.parametrize("queue", ["queue_1214.yaml", "queue_1214_kaggle012.yaml", "queue_1214_001.yaml"])
def test_queue_plan_names_exist(queue):
    """대기열에 적은 조건 이름 · 스크립트가 실제로 있고, 진행률에 세는 이름이 인자와 맞는다."""
    cfg = yaml.safe_load((ROOT / "configs/dl_lab.yaml").read_text("utf-8"))
    for st in yaml.safe_load((ROOT / "configs" / queue).read_text("utf-8"))["steps"]:
        assert (ROOT / "scripts/bank070" / st["script"]).exists()
        args = [str(x) for x in st["args"]]
        if st["script"] == "run_lab_aug.py":
            assert [f"aug_{m}" for m in args[1:]] == st["runs"] and set(args[1:]) <= set(AUG.METHODS)
        elif "{tmp}" not in " ".join(args):
            g = args[1:next((k for k, x in enumerate(args[1:], 1) if x.startswith("--")), len(args))]
            a = type("A", (), {"groups": g, "only": args[args.index("--only") + 1:] if "--only" in args else None})
            assert sorted(n for _, n, _ in RUN.jobs_of(cfg, a)) == sorted(st["runs"])


def test_split14_changes_one_factor_at_a_time():
    g = yaml.safe_load((ROOT / "configs/dl_lab.yaml").read_text("utf-8"))["groups"]
    c = {k: {x: y for x, y in v.items() if x != "n_eval"} for k, v in g["split14"].items()}
    assert c["q1_long"] == {**c["q0_old"], "steps": 3000} and c["q2_noweek"] == {**c["q0_old"], "drop": ["weekday"]}
    assert c["q3_both"] == {**c["q1_long"], **c["q2_noweek"]}
    assert {**c["q4_new_week"], "drop": ["weekday"]} == g["sens"]["s1_gine"]


def test_queue_continues_after_failure_and_writes_status(data, tmp_path, capsys):
    """전체 경로: 증강 → 그래프 → 일부러 실패하는 단계 → 그것을 기다리는 단계(건너뜀) → 다음 단계. 다시 실행하면 새 학습이 없다."""
    plan = {"steps": [
        {"name": "a", "script": "run_lab_aug.py", "args": ["--methods", "none", "replicate", *SMALL[:-1]], "runs": ["aug_none", "aug_replicate"]},
        {"name": "bad", "script": "run_lab.py", "args": ["--groups", "없는묶음"], "runs": []},
        {"name": "after_bad", "needs": "bad", "script": "run_lab.py", "args": ["--groups", "ref"], "runs": []},
        {"name": "g", "script": "run_lab.py", "args": ["--groups", "split14", "--only", "q0_old", "--seeds", "42", "--folds", "5", "--device", "cpu",
                                                          "--set", "steps=6", "n_eval=2"], "runs": ["q0_old"]}]}
    (tmp_path / "q.yaml").write_text(yaml.safe_dump(plan, allow_unicode=True), "utf-8")
    cmd = ["--queue", str(tmp_path / "q.yaml"), "--data", str(data), "--out", str(tmp_path / "o"), "--allow-cpu", "--extra", "no-count-check"]
    assert Q.main(cmd) == 1
    s = json.loads((tmp_path / "o/status_1214.json").read_text("utf-8"))
    assert [(x["step"], x["state"], x["done"], x["total"]) for x in s["steps"]] == [("a", "완료", 2, 2), ("bad", "실패", 0, 0), ("after_bad", "건너뜀", 0, 0), ("g", "완료", 1, 1)]
    assert s["current"] is None
    t = {p: p.stat().st_mtime_ns for p in (tmp_path / "o").rglob("s42_d5.json")}
    assert Q.main(cmd) == 1 and t == {p: p.stat().st_mtime_ns for p in t} and len(t) == 3
    capsys.readouterr()
    assert Q.main([*cmd, "--status"]) == 0 and "1/1" in capsys.readouterr().out


def test_split14_summary(tmp_path, capsys):
    S = _load("split14_lab")
    h = [{"step": 4 * k, "val_ap": v} for k, v in enumerate([.1, .3] + [.2] * 40 + [.9] * 5, 1)]
    assert S.early_stop(h) == (.3, 8 + 120)                       # 늦게 오르는 구간을 보지 못하고 멈춘다
    for n, v in {"s1_mlp": .01, "q0_old": .02, "q1_long": .3, "q2_noweek": .02, "q3_both": .3}.items():
        for s in range(5):
            for d in (3, 4, 5):
                f = tmp_path / "HI-Small-012A-x" / n / f"s{s}_d{d}.json"
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"seed": s, "val_day": d, "ap": v + s / 1000, "train_ap": .5, "history": h}), "utf-8")
    assert S.main(["--out", str(tmp_path)]) == 0
    r = json.loads((tmp_path / "split14_012.json").read_text("utf-8"))
    assert {k: v["verdict"] for k, v in r["runs"].items()} == {"s1_mlp": "못 찾음", "q0_old": "못 찾음", "q1_long": "찾음", "q2_noweek": "못 찾음", "q3_both": "찾음"}
    assert r["effects"]["학습량(요일 포함)"]["verdict"] == "효과 있음" and r["effects"]["요일 제외(800회)"]["verdict"] == "확인 안 됨"


@pytest.mark.parametrize("queue", ["queue_1214.yaml", "queue_1214_kaggle012.yaml", "queue_1214_001.yaml"])
def test_every_queue_condition_runs_on_synthetic_data(tmp_path, queue):
    """대기열의 모든 조건을 아주 짧게 한 번씩 돌린다(시드 42 · 9/6). 012 · 001 은 은행 문자열만 다르다."""
    bank = "001" if "001" in queue else "012"
    d = make_data(tmp_path / "a", n_per_day=120, bank=bank, n_acc=60)
    f, e = pl.read_parquet(d / "features.parquet"), pl.read_parquet(d / "edges.parquet")
    f.with_columns((pl.col("day") % 7 + 1).alias("weekday")).write_parquet(d / "features.parquet")
    e.with_columns(pl.col("t") + pl.Series(np.random.default_rng(1).integers(0, 1440, e.height))).write_parquet(d / "edges.parquet")
    g = json.loads((d / "feature_groups.json").read_text("utf-8"))
    g["basic"].append("weekday")
    (d / "feature_groups.json").write_text(json.dumps(g, ensure_ascii=False), "utf-8")
    out, want = tmp_path / "o", set()
    for st in yaml.safe_load((ROOT / "configs" / queue).read_text("utf-8"))["steps"]:
        args = [str(x) for x in st["args"]]
        if "{tmp}" in args:                     # 스모크 단계 자체(갱신 30회)는 아래에서 같은 조건을 더 짧게 확인한다
            continue
        base = ["--data", str(d), "--out", str(out), *args]
        if st["script"] == "run_lab_aug.py":
            assert AUG.main([*base, *SMALL]) == 0
        else:
            assert RUN.main([*base, "--no-count-check", "--device", "cpu", "--seeds", "42", "--folds", "5", "--set", "steps=4", "n_eval=2"]) == 0
        want |= set(st["runs"])
    assert {p.parent.name for p in out.rglob("s42_d5.json")} == want and not list(out.rglob("_failed/*"))


def test_finished_lab_runs_are_recognized():
    """hist 설정을 추가하기 전(12/12)의 지문을 새 코드가 같은 실행으로 본다. 새 설정을 켠 조건은 예전 지문과 섞이지 않는다."""
    cfg = yaml.safe_load((ROOT / "configs/dl_lab.yaml").read_text("utf-8"))
    sp = dict(cfg["groups"]["sens"]["s1_gine"])
    c = {**cfg["presets"][sp.pop("preset")], **sp}
    old = {k: v for k, v in {**L.BASE, **c}.items() if k != "hist"}
    want = sha256_obj({"c": old, "seed": 42, "day": 5, "data": "v"})[:12]
    assert want in RUN.signatures(c, 42, 5, "v") and want not in RUN.signatures({**c, "hist": "day"}, 42, 5, "v")
