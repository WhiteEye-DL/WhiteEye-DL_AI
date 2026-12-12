"""은행 시야(070 · 012) 딥러닝 임시 실험 실행(Colab T4 · CPU). 끝난 실행은 건너뛰므로 끊기면 같은 명령을 다시 실행한다.

  python scripts/bank070/run_dl.py --config configs/bank070_dl.yaml --data <070A 폴더> [<012A 폴더> ...] --out <결과 폴더>
      [--stages mlp gnn relinj control augment] [--only resmlp_tx ...] [--seeds 42] [--device cuda] [--set mlp.epochs=2]

결과: <out>/<data_version>/<단계>/<실행>_s<시드>/
  config.json · history.json · metrics_inner.json(9/6 만) · scores.parquet(tx_id, score · day 5~7 전체) · model.pt · DONE
평가일(9/7~8) 지표는 여기서 계산하지 않는다(라벨을 읽지 않음). scripts/bank070/eval_dl.py 를 따로 쓴다.
"""
from __future__ import annotations

import argparse
import functools
import gc
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.dl070 import augment as A  # noqa: E402
from whiteeye.dl070 import train as T  # noqa: E402
from whiteeye.dl070.data import INNER_DAY, LAST_DAY, TRAIN_DAYS, Bank070, load_bank070  # noqa: E402
from whiteeye.evaluate import rank_order  # noqa: E402
from whiteeye.gpu import measure  # noqa: E402
from whiteeye.utils import save_json, sha256_obj  # noqa: E402

CODE = ["src/whiteeye/dl070/data.py", "src/whiteeye/dl070/train.py", "src/whiteeye/dl070/augment.py",
        "src/whiteeye/dl070/pyg_models.py",
        "src/whiteeye/models/snapshot_gnn.py", "src/whiteeye/baselines/models.py", "src/whiteeye/baselines/losses.py"]


def say(s):
    print(s, flush=True)


@functools.lru_cache
def git_info() -> dict:
    def g(*a):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, timeout=20).stdout.strip()
        except OSError:
            return ""
    return {"commit": g("rev-parse", "HEAD") or "unknown", "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(g("status", "--porcelain", "--untracked-files=no"))}


def parse_set(cfg: dict, items) -> dict:
    """--set mlp.epochs=2 처럼 값 하나를 바꾼다(시험용). 바뀐 설정은 config.json 과 서명에 남는다."""
    for it in items or []:
        k, v = it.split("=", 1)
        node = cfg
        *path, last = k.split(".")
        for p in path:
            node = node[p]
        if last not in node:
            raise KeyError(k)
        node[last] = yaml.safe_load(v)
    return cfg


def gnn_config(cfg: dict, spec: dict) -> tuple[dict, dict]:
    """그 모델에 쓰이는 설정만 남긴다. gine 은 모델 이름을 넣기 전(20cd629)과 서명이 같아 이미 끝난 실행을 건너뛴다."""
    m = spec["model"]
    g = {k: v for k, v in cfg["gnn"].items() if k not in ("gat", "pna", "note")}
    if m == "gine":
        return {k: v for k, v in spec.items() if k != "model"}, g
    if m == "gine_mean":
        return spec, g
    key = {"gat_pyg": "gat", "pna_pyg": "pna"}[m]
    return spec, {**g, key: cfg["gnn"][key], "note": cfg["gnn"]["note"]}


def spec_config(cfg: dict, spec: dict) -> dict:
    """그 실행의 결과를 정하는 설정만 모은다(서명 = 이 값 + 시드 + data_version)."""
    c = {"spec": spec}
    if spec["kind"] == "augment":
        enc = cfg["augment"]["encoder"]
        es, g = gnn_config(cfg, cfg["stages"]["gnn"][enc])
        c.update(augment=cfg["augment"], gnn=g, encoder_spec=es)
    elif spec["kind"] == "gnn":
        c["spec"], c["gnn"] = gnn_config(cfg, spec)
    else:
        c[spec["kind"]] = cfg[spec["kind"]]
    return json.loads(json.dumps({k: ({a: b for a, b in v.items() if a != "seeds"} if k in ("spec", "encoder_spec") else v)
                                  for k, v in c.items()}))


def is_done(rd: Path, sig: str) -> bool:
    """DONE 이 있고 설정이 같으면 건너뛴다. 설정이 다르면 덮어쓰지 않고 멈춘다."""
    f = rd / "DONE"
    if not f.exists():
        return False
    old = json.loads(f.read_text("utf-8"))["signature"]
    if old != sig:
        raise RuntimeError(f"{rd.name}: 다른 설정(서명 {old})의 결과가 이미 있음. 덮어쓰지 않습니다. --out 을 새 폴더로 바꾸세요")
    return True


# ---------------------------------------------------------------------------- 실행 종류
def run_mlp(D: Bank070, spec, cfg, seed, dev, y, ctx):
    X, names = D.matrix(spec["features"])
    if spec.get("inject"):
        X = T.inject_signal(X, names, y, D.day, spec["inject"])
    tr, ho, sc = np.isin(D.day, TRAIN_DAYS), D.day == INNER_DAY, np.isin(D.day, T.SCORE_DAYS)
    up = lambda m: torch.from_numpy(X[m]).to(dev)  # noqa: E731
    Xtr = up(tr)
    m, hist, best = T.fit_dense(Xtr, torch.from_numpy(y[tr].astype(np.float32)).to(dev), up(ho), y[ho], cfg["mlp"], seed,
                                dev, log=say)
    return m, hist, best, T.predict_dense(m, up(sc)), {"input_columns": names, "train_ap_at_best": T._ap(y[tr], T.predict_dense(m, Xtr))}


def run_gnn(D: Bank070, spec, cfg, seed, dev, y, ctx):
    from whiteeye.models.snapshot_train import predict_days
    mark, extra = None, {}
    if spec.get("relational_task"):
        y, mark, extra = T.relational_task(D, spec["relational_task"], seed)
        ctx["y_used"] = y
    G, names = T.build_graph(D, y, spec["features"], cfg["gnn"], dev, spec.get("control"), seed, edge_extra=mark)
    m, hist, best = T.fit_gnn(G, cfg["gnn"], seed, log=say, kind=spec["model"])
    s = predict_days(m, G, T.SCORE_DAYS)[np.isin(D.day, T.SCORE_DAYS)]
    tr = np.isin(D.day, TRAIN_DAYS)
    return m, hist, best, s, {"input_columns": names, **extra, "n_nodes": G.n_nodes,
                              "train_ap_at_best": T._ap(y[tr], predict_days(m, G, TRAIN_DAYS)[tr]),
                              "message_edges": {d: int(G.snapshot(d)[0].shape[1]) for d in range(1, LAST_DAY + 1)},
                              "pos_weight": float((y[tr] == 0).sum() / (y[tr] == 1).sum())}


def run_augment(D: Bank070, spec, cfg, seed, dev, y, ctx):
    """같은 시드의 GNN 인코더를 불러와 고정하고, 임베딩 위 헤드만 새로 학습한다."""
    ac = cfg["augment"]
    enc = ac["encoder"]
    es = cfg["stages"]["gnn"][enc]
    erd = ctx["base"] / "gnn" / f"{enc}_s{seed}"
    if not is_done(erd, signature(cfg, es, seed, D.data_version)):
        raise RuntimeError(f"인코더 {erd.name} 이 아직 없음. gnn 단계를 먼저 실행하세요")
    if ctx.get("emb_key") != (enc, seed):
        G, _ = T.build_graph(D, y, es["features"], cfg["gnn"], dev, es.get("control"), seed)
        model = T.new_gnn(es["model"], G, cfg["gnn"])
        model.load_state_dict(torch.load(erd / "model.pt", map_location=dev, weights_only=True)["model"])
        Z = T.edge_embeddings(model, G, range(1, LAST_DAY + 1))
        tr = torch.from_numpy(np.isin(D.day, TRAIN_DAYS)).to(dev)
        Z = (Z - Z[tr].mean(0)) / Z[tr].std(0).clamp_min(1e-6)        # day 1~4 임베딩으로만 표준화
        ctx.update(emb_key=(enc, seed), emb=Z, gan={})
        del G, model
    Z = ctx["emb"]
    trn, ho, sc = np.isin(D.day, TRAIN_DAYS), D.day == INNER_DAY, np.isin(D.day, T.SCORE_DAYS)
    at = lambda m: Z[torch.from_numpy(np.flatnonzero(m)).to(dev)]  # noqa: E731
    Xtr, ytr = at(trn), torch.from_numpy(y[trn].astype(np.float32)).to(dev)
    P = at(trn & (y == 1))
    mult, method, pw, new, info = spec.get("mult", 0), spec["method"], None, None, {"method": spec["method"], "mult": spec.get("mult", 0)}
    n_new = len(P) * mult
    torch.manual_seed(seed)
    if torch.device(dev).type == "cuda":
        torch.cuda.manual_seed_all(seed)
    gen = torch.Generator().manual_seed(7000 + seed)
    if method == "weighted":
        pw = float(1 + mult)
    elif method == "replicate":
        new = A.replicate(P, n_new, gen)
    elif method == "interpolate":
        new = A.interpolate(P, n_new, gen, ac["knn"])
    elif method in ("gan", "gan_neg"):
        if ac["gan"]["kind"] != "wgan_gp":
            raise ValueError(ac["gan"]["kind"])
        if method not in ctx["gan"]:                 # 같은 인코더 · 시드면 GAN 은 한 번만 학습하고 수량만큼 앞에서 잘라 쓴다
            real = P
            if method == "gan_neg":                  # 대조: 음성을 같은 수만큼 골라 양성인 척 학습(CONTROLS A-c)
                neg = np.flatnonzero(trn & (y == 0))
                real = Z[torch.from_numpy(np.random.default_rng(5000 + seed).choice(neg, len(P), replace=False)).to(dev)]
            top = max(s.get("mult", 0) for s in cfg["stages"]["augment"].values())
            ctx["gan"][method] = A.wgan_gp(real, len(P) * top, gen, ac["gan"], log=say)
        new, info["gan_history"] = ctx["gan"][method]
        new = new[:n_new]
    elif method != "none":
        raise ValueError(method)
    if new is not None:
        info["diagnostics"] = A.diagnostics(P, new)
        Xtr, ytr = torch.cat([Xtr, new]), torch.cat([ytr, torch.ones(len(new), device=ytr.device)])
    info.update(n_aug=0 if new is None else len(new), pos_weight=pw, encoder_run=erd.name, embedding_dim=int(Z.shape[1]),
                note="임시 비교군. 인코더는 같은 학습일 라벨로 지도 학습돼 day 1~4 임베딩이 과적합돼 있을 수 있음")
    m, hist, best = T.fit_dense(Xtr, ytr, at(ho), y[ho], ac["head"], seed, dev, pos_weight=pw, log=say)
    return m, hist, best, T.predict_dense(m, at(sc)), info


RUN = {"mlp": run_mlp, "gnn": run_gnn, "augment": run_augment}


def signature(cfg, spec, seed, data_version) -> str:
    return sha256_obj({"cfg": spec_config(cfg, spec), "seed": seed, "data_version": data_version})[:12]


def run_one(D, name, spec, cfg, seed, dev, rd: Path, sig, ctx, cli):
    y = T.permute_labels(D.y, D.day, seed) if spec.get("permute_labels") else D.y
    res, started = {}, time.strftime("%Y-%m-%dT%H:%M:%S")
    ctx["y_used"] = y
    with measure("run", res):
        model, hist, best, s, info = RUN[spec["kind"]](D, spec, cfg, seed, dev, y, ctx)
    y = ctx["y_used"]                                # 순열 · 관계형 과제면 바뀐 라벨
    sc = np.isin(D.day, T.SCORE_DAYS)
    s = np.asarray(s, np.float64)
    if len(s) != sc.sum() or not np.isfinite(s).all():
        raise RuntimeError(f"점수 길이 · 값 오류: {len(s)} / {int(sc.sum())}")
    res = res["run"]
    meta = {"run": name, "seed": seed, "signature": sig, "status": "preliminary", "bank_id": D.bank, "scenario": "A",
            "data_version": D.data_version, "model": spec.get("model", spec["kind"]), **spec_config(cfg, spec), "command": cli, "git": git_info(),
            "code_sha256": ctx["code"], "started": started,
            "split": {"train_days": list(TRAIN_DAYS), "inner_day": INNER_DAY, "score_days": list(T.SCORE_DAYS), "train_neg_rate": 1.0},
            "platform": {"python": platform.python_version(), "torch": torch.__version__, "device": str(dev),
                         "gpu": torch.cuda.get_device_name(0) if torch.device(dev).type == "cuda" else None}}
    ydy = {"n_train": int(np.isin(D.day, TRAIN_DAYS).sum()), "pos_train": int((y[np.isin(D.day, TRAIN_DAYS)] == 1).sum()),
           "n_inner": int((D.day == INNER_DAY).sum()), "pos_inner": int((y[D.day == INNER_DAY] == 1).sum())}
    ho, tid = D.day[sc] == INNER_DAY, D.tx_id[sc]
    tp = {str(k): int((y[D.day == INNER_DAY][rank_order(s[ho], tid[ho])[:k]] == 1).sum()) for k in (50, 100, 200, 500)}
    # 임시 폴더에 다 쓴 뒤 옮기고 DONE 을 마지막에 쓴다(Drive 에서 끊겨도 반쯤 된 실행은 다시 돈다)
    tmp = rd.with_name(rd.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_json({**meta, "info": info}, tmp / "config.json")
    save_json(hist, tmp / "history.json")
    save_json({"run": name, "seed": seed, "inner_ap_0906": best.ap, "best_epoch": best.epoch, "train_ap_at_best": info.get("train_ap_at_best"),
               "note": "inner_ap_0906 은 에폭 중 최고값이라 무작위 AP 와 바로 비교하지 않는다(순열 실행과 비교)", "epochs_run": len(hist),
               "tp_inner_own_label": tp, "sec_per_epoch": round(float(np.median([h["sec"] for h in hist])), 3),
               **ydy, "base_rate_inner": ydy["pos_inner"] / ydy["n_inner"], "sec": res["sec"],
               "gpu_peak_mb": res["gpu_peak_mb"], "rss_mb": res["rss_mb"], "device": res["device"],
               "n_params": int(sum(p.numel() for p in model.parameters()))}, tmp / "metrics_inner.json")
    pl.DataFrame({"tx_id": D.tx_id[sc], "score": s}).write_parquet(tmp / "scores.parquet")
    torch.save({"model": best.state, "signature": sig}, tmp / "model.pt")
    if rd.exists():                                # DONE 없는 이전 시도만 여기 올 수 있다
        shutil.rmtree(rd)
    os.replace(tmp, rd)
    save_json({"signature": sig, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}, rd / "DONE")
    say(f"== {name} s{seed}: 9/6 AP {best.ap:.5f} (epoch {best.epoch}) {res['sec']:.0f}초(에폭당 {np.median([h['sec'] for h in hist]):.2f}초 × {len(hist)}), GPU {res['gpu_peak_mb']} MB")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/bank070_dl.yaml"))
    ap.add_argument("--data", required=True, nargs="+", help="은행별 데이터 폴더(여럿이면 차례로)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", nargs="*")
    ap.add_argument("--only", nargs="*", help="실행 이름")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--set", nargs="*", help="값 하나 바꾸기(시험용), 예: mlp.epochs=2")
    ap.add_argument("--no-count-check", action="store_true", help="합성 데이터 시험용: 기록 양성 수 대조 생략")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = parse_set(yaml.safe_load(Path(a.config).read_text("utf-8")), a.set)
    unknown = set(a.stages or []) - set(cfg["stages"])
    names = {n for s in cfg["stages"].values() for n in s}
    unknown |= set(a.only or []) - names
    if unknown:
        raise SystemExit(f"없는 이름: {sorted(unknown)}")
    cli = " ".join(sys.argv)
    return max([run_bank(d, a, cfg, cli) for d in a.data])


def run_bank(data, a, cfg, cli) -> int:
    t0 = time.perf_counter()
    D = load_bank070(data, check_counts=not a.no_count_check)
    seeds = cfg["seeds"][D.bank]
    jobs = [(st, n, sp, sd) for st, runs in cfg["stages"].items() if not a.stages or st in a.stages
            for n, sp in runs.items() if not a.only or n in a.only
            for sd in (sp.get("seeds") or seeds) if not a.seeds or sd in a.seeds]
    if not a.only:      # 증강은 시드별 인코더 임베딩을 한 번만 만들도록 시드 순서로
        jobs = [j for j in jobs if j[2]["kind"] != "augment"] + sorted((j for j in jobs if j[2]["kind"] == "augment"), key=lambda j: j[3])
    tr = np.isin(D.day, TRAIN_DAYS)
    say(f"은행 {D.bank} · 데이터 {D.data_version}: {len(D.day):,}행, 학습 {int(tr.sum()):,}(양성 {int((D.y[tr] == 1).sum())}), "
        f"9/6 {int((D.day == INNER_DAY).sum()):,}(양성 {int((D.y[D.day == INNER_DAY] == 1).sum())}), "
        f"특성 {({k: len(v) for k, v in D.groups.items()})}, {time.perf_counter() - t0:.0f}초, 장치 {a.device}")
    code = {c: hashlib.sha256((ROOT / c).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for c in CODE}
    ctx = {"base": Path(a.out) / D.data_version, "code": code}
    done = skip = fail = 0
    for k, (st, n, sp, sd) in enumerate(jobs, 1):
        rd = ctx["base"] / st / f"{n}_s{sd}"
        try:
            sig = signature(cfg, sp, sd, D.data_version)
            if is_done(rd, sig):
                skip += 1
                continue
            say(f"[{k}/{len(jobs)}] {st}/{n} s{sd}")
            run_one(D, n, sp, cfg, sd, a.device, rd, sig, ctx, cli)
            done += 1
        except Exception as e:  # noqa: BLE001  실패를 남기고 다음 실행으로
            fail += 1
            say(f"!! {n} s{sd} 실패: {e}")
            fd = ctx["base"] / "_failed"
            fd.mkdir(parents=True, exist_ok=True)
            (fd / f"{n}_s{sd}.txt").write_text(traceback.format_exc(), "utf-8")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    say(f"끝: 새로 {done} · 건너뜀 {skip} · 실패 {fail} / 전체 {len(jobs)}, {(time.perf_counter() - t0) / 60:.1f}분 → {ctx['base']}")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
