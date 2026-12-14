"""개별(A) 학습 실행기: 통합 입력과 같은지, 다른 은행 행이 들어오지 않는지, 갱신 수와 선택 규칙. 작성자 코드가 있는 PC 에서만 합성 자료로 돌린다."""
from __future__ import annotations

import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")
from test_bank070_dl import _load  # noqa: E402

A = _load("run_single_bank")
STUDY = Path(os.environ.get("WHITEEYE_JJM_STUDY", "C:/WhiteEye-DL/docs/02_research/team_inputs/2026-12-14_전종문_all_bank_lightgbm/code/study"))


def test_grid_and_author_stop_rule():
    g = A.grid(69, 6318, 4)
    assert g[:4] == [69, 138, 207, 276] and g[-1] == 25272 and {6318, 12636, 18954} <= set(g)
    k = {1: [.2, 0.], 2: [.1, 0.], 3: [.1, 0.], 4: [.9, 0.]}
    assert A.pick_like_author([1, 2, 3, 4], k) == 1              # 두 번 못 나아지면 4 번째는 보지 않는다
    assert A.pick_like_author([1, 2, 3, 4], {**k, 3: [.3, 0.]}) == 4
    assert A.updates_per_epoch({1: 513, 2: 512}, 512) == 3


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    if not (STUDY / "whiteeye_all_bank/run.py").exists():
        pytest.skip("작성자 코드가 없음")
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True                               # 작성자 폴더에 아무것도 쓰지 않는다
    sys.path.insert(0, str(STUDY))
    import importlib.util
    spec = importlib.util.spec_from_file_location("jjm_smoke", STUDY / "tests/test_smoke.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    from experiments.bank_detection import storage as S
    from whiteeye_all_bank import data as D
    from whiteeye_all_bank import run as R
    t = tmp_path_factory.mktemp("single")
    raw, gt, gv = m.fixture(t)
    yield Namespace(t=t, raw=raw, gt=gt, gv=gv, pooled=D.prepare(raw, gt, gv, t / "cache", t / "data"), D=D, R=R, S=S)
    sys.path.remove(str(STUDY))
    sys.dont_write_bytecode = old


def _views(env, name, banks, cache=True):
    a = Namespace(local=env.t / name / "l", output=env.t / name / "o", pooled_cache=env.t / "cache" if cache else None, raw=env.raw, group_train=env.gt, group_val=env.gv)
    return A.build_views(a, banks, env.D, env.S)


def test_views_equal_pooled_rows_bit_for_bit(env):
    cut, new = _views(env, "cut", ["012", "070"]), _views(env, "new", ["012", "070"], cache=False)
    P = env.pooled
    for b in ("012", "070"):
        x, z = env.D.BankViews(cut[b]), env.D.BankViews(new[b])
        assert set(x.a) == set(z.a)
        for k in x.a:
            assert np.array_equal(x.a[k], z.a[k]), k             # 통합 캐시에서 자른 것 = 처음부터 만든 것
        for k in ("features", "data_id", "vocabulary"):
            assert x.manifest[k] == z.manifest[k] == P.manifest[k]
        rows = np.flatnonzero(P.a["view"] == P.manifest["target_codes"][b])
        assert np.array_equal(x.a["tx_id"], P.a["tx_id"][rows]) and len(x.train) < len(P.train)
        assert np.array_equal(x.tabular(np.arange(len(rows)), True), P.tabular(rows, True))
        for day in (2, 5, 7):                                    # 이웃 표본 · 간선 특성 · 계좌 프로필까지 통합과 같다
            q = np.flatnonzero(x.a["day"] == day)[:40]
            g, h = x.batch_graph(q, day, (4, 2), 42, "cpu"), P.batch_graph(rows[q], day, (4, 2), 42, "cpu")
            assert all(torch.equal(g[i], h[i]) for i in (0, 1, 3, 4))
            for lg, lh in zip(g[2], h[2]):
                assert all(torch.equal(u, v) for dg, dh in zip(lg, lh) for u, v in zip(vars(dg).values(), vars(dh).values()))


def test_new_flag_matches_direct_count(env):
    import csv
    rng, raw = np.random.default_rng(0), env.t / "new.csv"
    with raw.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(env.D.HEADER)
        for day in range(1, 10):                                 # 9/9 는 보지 않는 날
            for i in range(60):
                a, b = rng.choice(["012", "0012", "070"], 2)
                w.writerow([f"2022/09/{day:02} 00:{i:02}", a, f"{rng.integers(3):03X}", b, f"{rng.integers(3):03X}", 5., "US Dollar", 5., "US Dollar", "ACH", 0])
    seen, want = {}, {}
    for n, r in enumerate(list(csv.reader(raw.open(encoding="utf-8")))[1:]):
        if "012" in (r[1], r[3]) and r[0][:10] <= "2022/09/08":
            want[n] = seen.setdefault(tuple(r[1:10]), r[0][:10]) == r[0][:10]        # 같은 날 거래는 이전으로 치지 않는다
    ids = rng.permutation(list(want))
    got = A.new_bundle(raw, "012", ids, env.D)
    assert got.tolist() == [want[int(i)] for i in ids] and 0 < got.sum() < len(got)


def test_matched_training_is_the_author_training_for_the_first_epochs(env):
    data = env.D.BankViews(_views(env, "cut", ["012"])["012"])
    args = Namespace(batch=64, fanout=[4, 2], epochs=2, k=5)
    own = A.updates_per_epoch({d: len(r) for d, r in data.train_by_day.items()}, 64)
    one, two = env.R.GNN(data, "gine", args, 42, torch.device("cpu")), env.R.GNN(data, "gine", args, 42, torch.device("cpu"))
    one.fit(env.t / "f1")
    A.fit_matched(two, env.t / "f2", own * 2, {own, own * 2}, [own, own * 2], env.R, env.S, torch)("u4")
    log1, log2 = (json.loads((env.t / f / "training.json").read_text("utf-8")) for f in ("f1", "f2"))
    assert [h["validation"] for h in log1["history"]] == [h["validation"] for h in log2["history"]] and log2["u4_update"] == log1["best_epoch"] * own
    for k, v in one.model.state_dict().items():
        assert torch.equal(v, two.model.state_dict()[k]), k


def test_matched_training_resumes_to_the_same_model(env, monkeypatch):
    data = env.D.BankViews(_views(env, "cut", ["012"])["012"])
    args = Namespace(batch=64, fanout=[4, 2], epochs=2, k=5)

    def run(folder, R=env.R):
        net = env.R.GNN(data, "gine", args, 42, torch.device("cpu"))
        A.fit_matched(net, env.t / folder, 12, {3, 6, 12}, [6, 12], R, env.S, torch)("ubest")
        return net.model.state_dict(), json.loads((env.t / folder / "training.json").read_text("utf-8"))

    class Cut:                                                   # 두 번째 채점에서 끊긴다
        n = 0

        @classmethod
        def validation(cls, *a):
            cls.n += 1
            if cls.n == 2:
                raise KeyboardInterrupt
            return env.R.validation(*a)

    whole, log = run("r1")
    monkeypatch.setattr(A, "SAVE_SEC", 0)
    with pytest.raises(KeyboardInterrupt):
        run("r2", Cut)
    again, log2 = run("r2")
    assert log["history"] == log2["history"] and log["ubest_update"] == log2["ubest_update"]
    assert all(torch.equal(v, again[k]) for k, v in whole.items())


def test_end_to_end_writes_the_pooled_format(env):
    o = env.t / "e2e"
    cmd = ["--study", str(STUDY), "--raw", str(env.raw), "--group-train", str(env.gt), "--group-val", str(env.gv), "--pooled-cache", str(env.t / "cache"), "--local", str(env.t / "el"),
           "--output", str(o), "--banks", "012", "001", "--seeds", "42", "--batch", "64", "--fanout", "4", "2", "--epochs", "2", "--trees", "20", "--k", "5", "--device", "cpu"]
    assert A.main(cmd) == 0
    t = pl.read_csv(o / "results_by_bank_and_seed.csv", schema_overrides={"bank": pl.String})
    assert {"model", "seed", "bank", "split", "AP", "F1", "threshold", "rows", "positives", "k_per_day", "reviewed", "found", "tie_expected_found", "prediction_seconds",
            "found_09_06", "found_09_07", "found_09_08"} == set(t.columns)
    assert t.height == 2 * 4 * 2 and set(t["model"]) == {"A_lightgbm", "A_gine_e4", "A_gine_u4", "A_gine_ubest"}
    conf = [json.loads(p.read_text("utf-8")) for p in o.glob("runs/A_*/config.json")]
    assert {c["bank"] for c in conf} == {"012", "001"} and all(c["updates_per_epoch_pooled"] > c["updates_per_epoch_own"] for c in conf)
    e = pl.read_csv(o / "results_extra.csv", schema_overrides={"bank": pl.String})
    assert {"found_50", "found_100", "AP_new", "AP_new_ach", "tie_expected_50"} <= set(e.columns) and {"rule_new", "rule_new_ach"} <= set(e["model"])
    j = t.filter(pl.col("split") == "compare").join(e, on=["model", "seed", "bank", "split"], suffix="_e")
    assert j.height == 8 and np.allclose(j["AP"], j["AP_e"])
    old = (o / "results_by_bank_and_seed.csv").read_bytes()
    stamp = {p: p.stat().st_mtime_ns for p in o.glob("runs/*/seed_*/*/training.json")}
    t.filter(pl.col("model").is_in(["A_lightgbm", "A_gine_e4"])).with_columns(pl.col("model").replace({"A_gine_e4": "gine", "A_lightgbm": "lightgbm"})).write_csv(env.t / "p.csv")
    assert A.main([*cmd, "--pooled-results", str(env.t / "p.csv")]) == 0                                  # 다시 돌리면 끝난 것은 건너뛰고 값이 같다
    assert (o / "results_by_bank_and_seed.csv").read_bytes() == old and all(p.stat().st_mtime_ns == v for p, v in stamp.items())
    c = pl.read_csv(o / "compare_P_A.csv")
    assert c.height == 16 and (c.filter(pl.col("model").is_in(["A_lightgbm", "A_gine_e4"]))["P_minus_A"].abs() < 1e-12).all()


def test_split_run_summary_and_input_check(env, capsys):
    """나눠 돌리기 · 건너뛰기 · 입력 지문 · 학습 없는 비교."""
    o = env.t / "split"
    base = ["--study", str(STUDY), "--raw", str(env.raw), "--group-train", str(env.gt), "--group-val", str(env.gv), "--pooled-cache", str(env.t / "cache"), "--local", str(env.t / "sl"),
            "--output", str(o), "--banks", "012", "001", "--batch", "64", "--fanout", "4", "2", "--epochs", "1", "--trees", "20", "--k", "5", "--device", "cpu"]
    ref = env.t / "h.json"
    assert A.main([*base, "--prepare-only", "--hashes", str(ref)]) == 0
    assert A.main([*base, "--prepare-only", "--check-hashes", str(ref)]) == 0 and "비트까지" in capsys.readouterr().out
    h = json.loads(ref.read_text("utf-8"))
    near, bad = json.loads(json.dumps(h)), json.loads(json.dumps(h))
    near["012"]["arrays"]["features"]["sha256"] = "x"
    assert A.same_inputs(h, near) == ([], ["012: features"])
    bad["012"]["arrays"]["edge_order_0"]["sha256"] = "x"
    (env.t / "bad.json").write_text(json.dumps(bad), "utf-8")
    with pytest.raises(SystemExit, match="edge_order_0"):
        A.main([*base, "--prepare-only", "--check-hashes", str(env.t / "bad.json")])
    run = [*base, "--models", "gine_match", "--seeds", "42", "43", "--skip", "012:42"]
    for i in (0, 1):
        assert A.main([*run, "--shard", f"{i}/2", "--tag", f"_g{i}"]) == 0
    done = {(p.parents[1].name[2:5], p.parent.name) for p in o.glob("runs/A_*/seed_*/gine_match")}
    assert done == {("012", "seed_43"), ("001", "seed_42"), ("001", "seed_43")} and (o / "status_g1.json").exists()
    t = pl.read_csv(o / "results_by_bank_and_seed.csv", schema_overrides={"bank": pl.String})
    p = t.filter(pl.col("model") == "A_gine_ubest").with_columns(pl.lit("gine").alias("model"), pl.col("AP") - .1)
    p.filter(pl.col("seed") == 42).write_csv(env.t / "p42.csv")
    p.write_csv(env.t / "pall.csv")
    capsys.readouterr()
    assert A.main([*base, "--summary-only", "--pooled-results", str(env.t / "p42.csv"), str(env.t / "pall.csv")]) == 0      # 겹쳐도 값이 같으면 된다
    assert "갱신" not in capsys.readouterr().out and done == {(p.parents[1].name[2:5], p.parent.name) for p in o.glob("runs/A_*/seed_*/gine_match")}
    c = pl.read_csv(o / "compare_P_A_summary.csv", schema_overrides={"bank": pl.String}).filter(pl.col("model") == "A_gine_ubest")
    assert np.allclose(c["diff"], -.1) and set(c["verdict"]) == {"미완"}
    p.with_columns(pl.col("AP") + .01).write_csv(env.t / "p2.csv")
    with pytest.raises(SystemExit, match="AP 가 다른 행"):
        A.main([*base, "--summary-only", "--pooled-results", str(env.t / "pall.csv"), str(env.t / "p2.csv")])
    with pytest.raises(SystemExit, match="--output 을 나눈다"):                                          # 트리 수가 다른 실행을 같은 폴더에 두면 멈춘다
        for n in ("20", "40"):
            assert A.main([*base, "--models", "lightgbm", "--seeds", "42", "--banks", "012", "--trees", n]) == int(n == "40")
        A.main([*base, "--summary-only"])
