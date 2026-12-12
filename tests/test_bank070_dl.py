"""은행 시야 딥러닝 실행 스크립트 테스트(합성 데이터, CPU). 성능 확인이 아니다.

- 인과 조건: 미래 거래(날짜 · 상대 · 특성)를 바꿔도 이전 날짜 점수가 같다
- 재시작: 끝난 실행은 건너뛰고, 설정이 다르면 덮어쓰지 않는다
- 저장 형식: day 5~7 전체 후보의 (tx_id, score), 평가 라벨 · 평가 지표가 학습 쪽에 없음
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from whiteeye.bank_view import check_scores
from whiteeye.dl070 import augment as A
from whiteeye.dl070 import train as T
from whiteeye.dl070.data import check_no_ids, load_bank070

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", ROOT / "scripts/bank070" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


R, E = _load("run_dl"), _load("eval_dl")
GROUPS = {"basic": ["log_amt_paid_usd", "fmt_code"], "hist": ["src_out_cnt", "dst_in_cnt"], "rel": ["pair_cnt"], "mask": ["dst_snap_seen"],
          "categorical": {"fmt_code": {"n_known": 3, "unknown_code": -1}}, "note": "합성"}


def make_data(d: Path, n_per_day=250, bank="070", future_from=None, day8=False, n_acc=120) -> Path:
    """future_from=k 면 day >= k 거래의 상대 계좌 · 특성 · 라벨을 모두 바꾼다."""
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    days = np.repeat(np.arange(9 if day8 else 8), n_per_day)
    n = len(days)
    src, dst = rng.integers(0, 12, n), rng.integers(12, n_acc, n)
    y = (rng.random(n) < 0.08).astype(np.int8)
    amt, fmt, hist = rng.normal(size=n) + 2 * y, rng.integers(0, 3, n), rng.poisson(3, (n, 3)).astype(float)
    if future_from is not None:
        r2, m = np.random.default_rng(99), days >= future_from
        k = int(m.sum())
        dst[m], amt[m], fmt[m] = r2.integers(12, 120, k), r2.normal(5, 3, k), r2.integers(0, 5, k)
        y[m] = r2.integers(0, 2, k)
    tid = np.arange(n, dtype=np.uint32)
    hist[rng.random(n) < 0.1, 0] = np.nan
    pl.DataFrame({"tx_id": tid, "day": days.astype(np.int16), "log_amt_paid_usd": amt.astype(np.float32), "fmt_code": fmt.astype(np.int16),
                  "src_out_cnt": hist[:, 0], "dst_in_cnt": hist[:, 1], "pair_cnt": hist[:, 2],
                  "dst_snap_seen": (hist[:, 1] > 0).astype(np.int8)}).write_parquet(d / "features.parquet")
    pl.DataFrame({"tx_id": tid, "is_laundering": y}).write_parquet(d / "labels.parquet")
    pl.DataFrame({"tx_id": tid, "day": days.astype(np.int16), "t": days * 1440, "src": src, "dst": dst}).write_parquet(d / "edges.parquet")
    (d / "feature_groups.json").write_text(json.dumps(GROUPS, ensure_ascii=False), "utf-8")
    (d / "manifest.json").write_text(json.dumps({"data_version": f"syn-{bank}", "bank_id": bank}), "utf-8")
    return d


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return make_data(tmp_path_factory.mktemp("d") / "a")


SMALL = ["--no-count-check", "--device", "cpu", "--set", "mlp.epochs=2", "mlp.batch_size=256", "gnn.epochs=3", "gnn.hidden=16",
         "augment.head.epochs=2", "augment.gan.steps=5"]


def run(data, out, *extra):
    return R.main(["--data", *([str(d) for d in data] if isinstance(data, list) else [str(data)]), "--out", str(out), *extra, *SMALL])


# 종류마다 하나씩(전체 목록을 다 돌리면 로컬에서 몇 분 걸린다)
SOME = ["resmlp_tx", "resmlp_tx_hist_rel__permlabel", "resmlp_tx_hist_rel__inject", "gine_full", "gat_pyg_tx", "pna_pyg_full__permlabel",
        "pna_pyg_full__rewire", "gine_tx__relinj5", "aug_none", "aug_weighted_x3", "aug_replicate_x3", "aug_interpolate_x9", "aug_gan_x3",
        "aug_gan_x9", "aug_gan_neg_x9"]


def test_every_run_has_distinct_signature():
    cfg = yaml.safe_load((ROOT / "configs/bank070_dl.yaml").read_text("utf-8"))
    sig = {f"{st}/{n}": R.signature(cfg, sp, 42, "v") for st, v in cfg["stages"].items() for n, sp in v.items()}
    assert len(set(sig.values())) == len(sig) and set(cfg["seeds"]) == {"070", "012", "010"}
    assert len({k.split("/")[1] for k in sig}) == len(sig)


def test_run_resume_format_and_eval(tmp_path, capsys):
    data = make_data(tmp_path / "a", n_per_day=120)
    out = tmp_path / "o"
    assert run(data, out, "--only", *SOME, "--seeds", "42") == 0
    base = out / "syn-070"
    n_runs = len(SOME)
    dirs = [p.parent for p in base.glob("*/*/DONE")]
    assert len(dirs) == n_runs
    lab = pl.read_parquet(data / "edges.parquet")
    for rd in dirs:
        s = pl.read_parquet(rd / "scores.parquet")
        assert s.columns == ["tx_id", "score"] and s.schema == {"tx_id": pl.Int64, "score": pl.Float64}
        assert check_scores(lab.filter(pl.col("day") >= 5)["tx_id"].cast(pl.Int64), s) == []
        c, m = json.loads((rd / "config.json").read_text("utf-8")), json.loads((rd / "metrics_inner.json").read_text("utf-8"))
        assert c["status"] == "preliminary" and c["data_version"] == "syn-070" and c["git"]["commit"]
        assert "gpu_peak_mb" in m and m["sec"] > 0 and not any("eval" in k for k in m)
        h = json.loads((rd / "history.json").read_text("utf-8"))
        assert {"train_loss", "inner_ap"} <= set(h[0]) and max(x["inner_ap"] for x in h) == m["inner_ap_0906"]
        assert (rd / "model.pt").exists()
    capsys.readouterr()
    before = {p: p.stat().st_mtime_ns for p in base.glob("*/*/scores.parquet")}
    (base / "mlp/resmlp_tx_s42/DONE").unlink()                        # 저장 중 끊긴 실행 하나를 흉내
    assert run(data, out, "--only", *SOME, "--seeds", "42") == 0
    assert f"새로 1 · 건너뜀 {n_runs - 1} · 실패 0" in capsys.readouterr().out
    same = [p for p in before if p.parent.name != "resmlp_tx_s42"]
    assert all(p.stat().st_mtime_ns == before[p] for p in same)
    E.main(["--data", str(data), "--out", str(out)])
    d = pl.read_csv(base / "results_inner.csv")
    assert d.height == n_runs and set(d["day"]) == {"2022-09-06"} and not (base / "results_final.csv").exists()
    assert {"run", "seed", "ap", "random_ap", "perm_ap", "tp_50", "tp_100", "tp_200", "tp_500", "train_ap", "best_epoch", "sec",
            "gpu_peak_mb"} <= set(d.columns)
    g = d.filter(pl.col("run") == "pna_pyg_full__rewire").row(0, named=True)
    pr = d.filter(pl.col("run") == "pna_pyg_full__permlabel").row(0, named=True)
    assert g["perm_ref"] == "pna_pyg_full__permlabel" and g["perm_ap"] == pytest.approx(pr["ap"]) and pr["label"] == "permuted"
    assert d.filter(pl.col("run").str.contains("__relinj"))["perm_ap"].null_count() == 1
    E.main(["--data", str(data), "--out", str(out), "--final", "시험"])
    f = pl.read_csv(base / "results_final.csv")
    assert f.columns == d.columns and set(f["day"]) == {"2022-09-07", "2022-09-08", "all"}
    assert not f["run"].str.contains("inj").any() and set(f["label"]) == {"real"}
    x = f.filter((pl.col("run") == "gine_full"))
    assert x.filter(pl.col("day") == "all")["tp_50"][0] == x.filter(pl.col("day") != "all")["tp_50"].sum()


def test_changed_config_is_not_overwritten(data, tmp_path):
    out = tmp_path / "o"
    assert run(data, out, "--only", "resmlp_tx", "--seeds", "42") == 0
    f = out / "syn-070/mlp/resmlp_tx_s42/scores.parquet"
    b = f.read_bytes()
    assert R.main(["--data", str(data), "--out", str(out), "--only", "resmlp_tx", "--seeds", "42", *SMALL[:3], "--set", "mlp.epochs=1"]) == 1
    assert f.read_bytes() == b


def test_seeds_follow_bank_and_two_banks_in_one_call(data, tmp_path):
    d = make_data(tmp_path / "b", bank="012")
    assert run([data, d], tmp_path / "o", "--only", "resmlp_tx") == 0
    assert len(list((tmp_path / "o/syn-070/mlp").glob("resmlp_tx_s*/DONE"))) == 3
    assert len(list((tmp_path / "o/syn-012/mlp").glob("resmlp_tx_s*/DONE"))) == 5


@pytest.mark.parametrize("only", ["resmlp_tx_hist_rel", "gine_full", "gat_pyg_tx", "pna_pyg_full", "pna_pyg_full__rewire", "gine_full__noedge", "gine_tx__nodeperm_daily"])
def test_future_change_does_not_move_past_scores(tmp_path, only):
    """day 7 거래를 모두 바꿔도 day 5~6 점수와 학습 결과가 같다."""
    res = []
    for i, f in enumerate((None, 7)):
        d = make_data(tmp_path / f"d{i}", future_from=f)
        assert run(d, tmp_path / f"o{i}", "--only", only, "--seeds", "42") == 0
        s = pl.read_parquet(next((tmp_path / f"o{i}").glob(f"*/*/{only}_s42/scores.parquet")))
        res.append(s.join(pl.read_parquet(d / "edges.parquet").select(pl.col("tx_id").cast(pl.Int64), "day"), on="tx_id"))
    a, b = (r.filter(pl.col("day") < 7)["score"].to_numpy() for r in res)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
    assert not np.allclose(*(r.filter(pl.col("day") == 7)["score"].to_numpy() for r in res))


def test_same_day_edges_not_in_message_graph(data):
    D = load_bank070(data, check_counts=False)
    cfg = {"edge_features": "tx"}
    G, _ = T.build_graph(D, D.y, "tx", cfg, "cpu")
    for d in range(1, 8):
        ei, ea = G.snapshot(d)
        assert ei.shape[1] == int((D.day < d).sum()) and float(ea[:, -1].min()) >= 0.1 - 1e-6
    N, _ = T.build_graph(D, D.y, "tx", cfg, "cpu", "nomsg")
    assert N.snapshot(5)[0].shape[1] == 0
    W, _ = T.build_graph(D, D.y, "tx", cfg, "cpu", "rewire")
    e, w = G.snapshot(5)[0], W.snapshot(5)[0]
    assert torch.equal(e[0], w[0]) and torch.equal(e[1].sort().values, w[1].sort().values) and not torch.equal(e[1], w[1])


def test_data_rules(tmp_path):
    D = load_bank070(make_data(tmp_path / "a", day8=True), check_counts=False)
    assert D.day.max() == 7 and (D.y[D.day >= 6] == -1).all() and (D.y[D.day == 0] == -1).all()
    M, names = D.matrix("tx_hist_rel")
    num = names.index("log_amt_paid_usd")
    tr = np.isin(D.day, (1, 2, 3, 4))
    assert abs(M[tr, num].mean()) < 1e-3 and abs(M[tr, num].std() - 1) < 1e-3       # 적합 = day 1~4
    assert "src_out_cnt_isna" in names and not any(n.startswith("fmt_code") and "-1" in n for n in names)
    for bad in ("src", "dst_account", "tx_id", "from_bank", "node_id", "is_laundering"):
        with pytest.raises(ValueError):
            check_no_ids([bad])
    with pytest.raises(ValueError, match="기록"):
        load_bank070(tmp_path / "a")


def test_unknown_entity_type_is_harmless(tmp_path):
    """accounts.csv 가 없으면 법인 유형이 모두 -1 이다. 상수 열 하나가 될 뿐 학습 입력은 정상이다."""
    d = make_data(tmp_path / "a")
    f = pl.read_parquet(d / "features.parquet").with_columns(pl.lit(-1, pl.Int16).alias("src_entity_type"))
    f.write_parquet(d / "features.parquet")
    g = {**GROUPS, "basic": [*GROUPS["basic"], "src_entity_type"], "categorical": {**GROUPS["categorical"], "src_entity_type": {}}}
    (d / "feature_groups.json").write_text(json.dumps(g), "utf-8")
    M, names = load_bank070(d, check_counts=False).matrix("tx")
    assert (M[:, names.index("src_entity_type=-1")] == 1).all() and np.isfinite(M).all()


def test_permutation_keeps_daily_counts():
    day = np.repeat(np.arange(8), 100)
    y = (np.random.default_rng(1).random(800) < 0.1).astype(np.int8)
    p = T.permute_labels(y, day, 42)
    m = (day >= 1) & (day <= 5)
    assert (p[~m] == y[~m]).all() and (p[m] != y[m]).any() and (p[day == 5] != y[day == 5]).any()
    assert all(p[day == d].sum() == y[day == d].sum() for d in range(8))


def test_augment_same_count_and_diagnostics():
    P = torch.randn(20, 8, generator=torch.Generator().manual_seed(0))
    g = lambda: torch.Generator().manual_seed(1)  # noqa: E731
    r, i = A.replicate(P, 90, g()), A.interpolate(P, 90, g(), 5)
    w, _ = A.wgan_gp(P, 90, g(), {"noise": 4, "hidden": 8, "steps": 3, "critic_steps": 1, "lr": 1e-3, "gp": 10.0, "batch": 16}, log=lambda *_: None)
    assert r.shape == i.shape == w.shape == (90, 8)
    assert A.diagnostics(P, r)["share_copy_of_real"] == 1.0 and A.diagnostics(P, i)["share_copy_of_real"] < 0.2


def test_injected_signal_is_found(tmp_path):
    """양성 대조: 신호를 넣으면 같은 학습 코드가 9/6 에서 찾는다. 평가일 입력은 그대로."""
    D = load_bank070(make_data(tmp_path / "a", n_per_day=600), check_counts=False)
    D.X[:, D.cols.index("log_amt_paid_usd")] = np.random.default_rng(5).normal(size=len(D.day))
    X, names = D.matrix("tx")
    Z = T.inject_signal(X, names, D.y, D.day, {"feature": "log_amt_paid_usd", "share": 1.0, "shift": 3.0})
    assert (Z[D.day >= 6] == X[D.day >= 6]).all() and (Z[D.y == 1] != X[D.y == 1]).any()
    tr, ho = np.isin(D.day, (1, 2, 3, 4)), D.day == 5
    cfg = {"arch": "resmlp", "width": 32, "blocks": 1, "dropout": 0.0, "lr": 1e-2, "weight_decay": 0.0, "batch_size": 256,
           "epochs": 8, "patience": 8, "loss": "bce"}
    fit = lambda M: T.fit_dense(torch.from_numpy(M[tr]), torch.from_numpy(D.y[tr].astype(np.float32)),  # noqa: E731
                                torch.from_numpy(M[ho]), D.y[ho], cfg, 0, "cpu", log=lambda *_: None)[2].ap
    assert fit(Z) > 0.6 > 0.35 > fit(X)


@pytest.mark.parametrize("kind", ["gine", "gine_mean", "gat_pyg", "pna_pyg"])
def test_relational_task_needs_messages(tmp_path, kind):
    """관계형 양성 대조: 메시지가 있으면 풀리고, 차단 · 간선 섞기에서는 무작위 근처다. 표식은 대상 입력에 없다."""
    D = load_bank070(make_data(tmp_path / "a", n_per_day=400, n_acc=250), check_counts=False)
    y, mark, info = T.relational_task(D, {"pos_multiple": 1}, 0)
    for d in (1, 5):                                        # 라벨 = 바로 전날 표식 거래를 받은 수취 계좌(정의대로 다시 계산)
        seen = set(D.dst[(D.day == d - 1) & (mark > 0)])
        assert (y[D.day == d] == np.isin(D.dst[D.day == d], list(seen))).all()
    assert (y[D.day >= 6] == -1).all() and mark[D.day >= 5].sum() == 0
    cfg = {"hidden": 32, "layers": 2, "lr": 1e-2, "epochs": 70, "patience": 70, "loss": "weighted_bce", "edge_features": "tx",
           "gat": {"heads": 4}, "pna": {"aggregators": ["mean", "min", "max", "std"], "scalers": ["identity", "amplification", "attenuation"], "towers": 1}}
    ap = {}
    for c in (None, "nomsg", "rewire"):
        G, names = T.build_graph(D, y, "tx", cfg, "cpu", c, 0, edge_extra=mark)
        assert G.xt.shape[1] == len(names) == G.xe.shape[1] - 2       # 엣지 쪽에만 표식 · 경과일 두 열
        ap[c] = T.fit_gnn(G, cfg, 0, log=lambda *_: None, kind=kind)[2].ap
    base = (y[D.day == 5] == 1).mean()
    assert ap[None] > 0.4 and ap[None] > 1.5 * max(ap["nomsg"], ap["rewire"]), (kind, ap, base)


def test_pna_degree_ignores_unseen_nodes():
    from whiteeye.dl070.pyg_models import degree_hist
    ix = torch.tensor([0, 0, 1])
    assert torch.equal(degree_hist(ix, 3), degree_hist(ix, 50)) and degree_hist(ix, 3)[0] == 0


def test_signatures_of_finished_runs_unchanged():
    """MLP 34개 · GINE 24개가 Drive 에 이미 있다(20cd629 로 실행). 서명이 바뀌면 다시 돌거나 멈추므로 고정한다."""
    cfg = yaml.safe_load((ROOT / "configs/bank070_dl.yaml").read_text("utf-8"))
    sp = cfg["stages"]["mlp"]["resmlp_tx_hist_rel"]
    a = R.signature(cfg, sp, 42, "v")
    cfg["gnn"]["hidden"], cfg["augment"]["knn"] = 1, 1
    assert R.signature(cfg, sp, 42, "v") == a == "0e8cc1ef647e"
    g = {n: R.signature(yaml.safe_load((ROOT / "configs/bank070_dl.yaml").read_text("utf-8")), cfg["stages"]["gnn"][n], 42, "v")
         for n in ("gine_tx", "gine_full", "gine_full__permlabel")}
    assert g == {"gine_tx": "720478071c30", "gine_full": "534ff6a4b17b", "gine_full__permlabel": "d9a1045a613e"}


def test_node_permutation_controls(data):
    """nodeperm 은 모든 날 같은 순열, nodeperm_daily 는 날마다 다른 순열. 대상 거래의 계좌 번호와 엣지 특성은 그대로."""
    D = load_bank070(data, check_counts=False)
    G, F, N = (T.build_graph(D, D.y, "tx", {"edge_features": "tx"}, "cpu", c)[0] for c in (None, "nodeperm", "nodeperm_daily"))
    for H, same in ((F, True), (N, False)):
        m = []
        for d in (4, 6):
            (a, ea), (b, eb) = G.snapshot(d), H.snapshot(d)
            assert torch.equal(ea, eb) and not torch.equal(a, b)
            mp = {}
            assert all(mp.setdefault(int(x), int(y)) == int(y) for x, y in zip(a.flatten(), b.flatten()))      # 순열(일대일)
            m.append(mp)
        assert (all(m[1][k] == v for k, v in m[0].items())) is same
        assert torch.equal(H.src, G.src) and torch.equal(H.xt, G.xt)


def test_gine_mean_changes_only_aggregation(data):
    """같은 시드에서 초기값이 gine 과 같고, 메시지를 막으면 출력도 같다. 이웃을 똑같이 두 번 넣으면 gine 만 값이 달라진다."""
    D = load_bank070(data, check_counts=False)
    cfg = {"hidden": 16, "layers": 2, "edge_features": "tx"}
    G, _ = T.build_graph(D, D.y, "tx", cfg, "cpu")
    ms = []
    for k in ("gine", "gine_mean"):
        torch.manual_seed(0)
        ms.append(T.new_gnn(k, G, cfg).eval())
    assert all(torch.equal(a, b) for a, b in zip(ms[0].state_dict().values(), ms[1].state_dict().values()))
    ei, ea = G.snapshot(5)
    h = [m.embed(G.x0, ei, ea) for m in ms]
    h2 = [m.embed(G.x0, torch.cat([ei, ei], 1), torch.cat([ea, ea])) for m in ms]
    assert not torch.allclose(h[0], h2[0], atol=1e-3) and torch.allclose(h[1], h2[1], atol=1e-4)
    assert torch.equal(ms[0].embed(G.x0, ei[:, :0], ea[:0]), ms[1].embed(G.x0, ei[:, :0], ea[:0]))


def test_diag_reads_checkpoints_only_until_inner_day(data, tmp_path):
    """진단은 저장된 체크포인트로 9/6 까지만 계산하고, 전체 창의 9/6 AP 는 학습 때 값과 같다."""
    G = _load("diag_gine")
    out = tmp_path / "o"
    assert run(data, out, "--only", "gine_full", "gine_full__nomsg", "--seeds", "42") == 0
    G.main(["--data", str(data), "--out", str(out), "--no-count-check", "--device", "cpu"])
    d = pl.read_csv(out / "syn-070/diag_gine.csv")
    assert set(d["day"]) == {1, 2, 3, 4, 5}
    for r, st in (("gine_full", "gnn"), ("gine_full__nomsg", "control")):
        m = json.loads((out / f"syn-070/{st}/{r}_s42/metrics_inner.json").read_text("utf-8"))
        x = d.filter((pl.col("run") == r) & (pl.col("day") == 5) & (pl.col("window") == "all"))
        assert x["ap"][0] == pytest.approx(m["inner_ap_0906"], rel=1e-4)
