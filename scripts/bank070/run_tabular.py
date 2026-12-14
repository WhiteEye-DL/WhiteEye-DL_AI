"""은행 시야 A(070 · 012 탐색) 정형 모델 · 기준선 · 통제 실험 실행(학습 day 1~4, 조기 종료 day 5). 평가 라벨(day 6~7)은 읽지 않는다.

사용: PYTHONPATH=src python scripts/bank070/run_tabular.py --data <wk1212_070A> [--only T01-basic ...] [--out outputs/wk1212]
결과: <out>/<exp_id>[_s<시드>]/{config.json, scores.parquet(day 5~7 전체), train_metrics.json(day 5 지표만)}
평가 day 6~7 지표는 모든 실행이 끝난 뒤 eval_tabular.py 가 한 번에 낸다.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from sklearn.metrics import average_precision_score  # noqa: E402

from whiteeye.baselines import bank070 as T  # noqa: E402
from whiteeye.baselines.fit_range import FitStats  # noqa: E402
from whiteeye.baselines.sampling import negative_undersample  # noqa: E402
from whiteeye.evaluate import at_k, selected_mask  # noqa: E402
from whiteeye.features.b1 import COL as B1  # noqa: E402
from whiteeye.features.leakage import check_feature_names  # noqa: E402

SEEDS = (42, 43, 44)
LGB = {  # 이름: (특성 묶음, 바꾸는 것)
    "T01-basic": ("basic", {}), "T02-hist": ("hist", {}), "T03-rel": ("rel", {}),
    "T03-repostop": ("rel", {"repo_stop": True}), "T04-spw": ("rel", {"spw": True}), "T05-neg20": ("rel", {"neg": 0.2}),
    "C01-noformat": ("rel", {"drop": "format"}), "C02-notime": ("rel", {"drop": "time"}),
    "C03-nocum": ("rel", {"drop": "cum"}), "C04-notimecum": ("rel", {"drop": "time+cum"}),
    "C05-nosrc": ("rel", {"drop": "src"}), "C06-noformatsrc": ("rel", {"drop": "format+src"}),
    "C07-id": ("rel", {"ids": True}),
    "C11-nodst": ("rel", {"drop": "dst"}), "C12-nosrcdst": ("rel", {"drop": "src+dst"}),
    "C13-day4only": ("rel", {"train_days": [4, 4]}),
    "E7-b1": ("rel", {"b1": "real"}), "E7-b1shuf": ("rel", {"b1": "shuffled"}),
    "N1-nopair": ("rel", {"drop": "pair"}),      # 12/14 사후 탐색: 신규 여부와 가장 닮은 거래쌍 3열 제거(--only 로만 실행)
}
PERM = 20
LODO_ITER = 100      # 학습일 교차 확인은 조기 종료 없이 고정 회차(탐색하지 않음)
BASE = ("B01-amount", "B02-format", "B03-hour", "B04-srcfreq", "B05-dstfreq", "B06-fmtamt", "B07-logreg", "C09-acctlookup")


class Data:
    def __init__(self, d: Path):
        self.dir = d
        self.man = json.loads((d / "manifest.json").read_text("utf-8")) if (d / "manifest.json").exists() else {}
        self.g = json.loads((d / "feature_groups.json").read_text("utf-8"))
        self.sets = T.column_sets(self.g)
        f = pl.read_parquet(d / "features.parquet").filter(pl.col("day").is_between(1, 7)).sort("tx_id")
        lab = pl.scan_parquet(d / "labels.parquet").select("tx_id", "is_laundering").join(
            f.lazy().filter(pl.col("day") <= 5).select("tx_id"), on="tx_id", how="semi").collect()   # day 6~7 라벨 제외
        day = f["day"].to_numpy()
        self.day, self.tx = day, f["tx_id"].cast(pl.Int64).to_numpy()
        self.cols = self.sets["rel"]
        if check_feature_names(self.cols) or self.man.get("status", "preliminary") != "preliminary":
            raise RuntimeError(f"특성 이름 · status 확인: {check_feature_names(self.cols)}")
        self.X = np.empty((f.height, len(self.cols)), np.float32)
        for j, c in enumerate(self.cols):
            self.X[:, j] = f[c].cast(pl.Float32).fill_null(np.nan).to_numpy()
        self.tr, self.ho, self.out = np.flatnonzero(day <= 4), np.flatnonzero(day == 5), np.flatnonzero(day >= 5)
        y = f.select("tx_id").join(lab, on="tx_id", how="left", maintain_order="left")["is_laundering"]
        if y.slice(0).is_null().to_numpy()[day <= 5].any() or not y.is_null().to_numpy()[day >= 6].all():
            raise RuntimeError("라벨 범위 오류")
        self.y = y.fill_null(0).to_numpy().astype(np.int8)      # day 6~7 자리는 0(쓰지 않음)
        del f
        gc.collect()

    def ids(self):
        e = pl.read_parquet(self.dir / "edges.parquet", columns=["tx_id", "src", "dst"])
        e = pl.DataFrame({"tx_id": self.tx}).join(e.with_columns(pl.col("tx_id").cast(pl.Int64)), on="tx_id", how="left",
                                                 maintain_order="left")
        return e["src"].to_numpy(), e["dst"].to_numpy()

    def col(self, c):
        return self.X[:, self.cols.index(c)]


def day5(D: Data, s_out: np.ndarray) -> dict:
    m = D.day[D.out] == 5
    y, s, tx = D.y[D.ho], s_out[m], D.tx[D.ho]
    sel = selected_mask(s, tx, np.full(len(y), 5), 500, "daily")
    r = at_k(y, sel)
    return {"day5_ap": float(average_precision_score(y, s)), "day5_hits500": r["hits"], "day5_recall500": r["recall"],
            "day5_pos": int(y.sum()), "day5_n": len(y)}


def save(D, out: Path, name, cfg, s_out, extra, t0):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"tx_id": D.tx[D.out], "score": np.asarray(s_out, np.float64)}).write_parquet(d / "scores.parquet")
    mi = psutil.Process().memory_info()
    met = {**day5(D, np.asarray(s_out, np.float64)), **extra, "sec": round(time.perf_counter() - t0, 1),
           "rss_mb": round(mi.rss / 2**20), "process_peak_mb": round(getattr(mi, "peak_wset", mi.rss) / 2**20)}
    (d / "train_metrics.json").write_text(json.dumps(met, ensure_ascii=False, indent=1), "utf-8")
    (d / "config.json").write_text(json.dumps({
        "run_id": name, "data_version": D.man.get("data_version"), "status": "preliminary", "bank_id": D.man.get("bank_id", "070"),
        "train_days": [1, 4], "early_stop_day": 5, "score_days": [5, 7], "n_train": int(len(D.tr)),
        "pos_train": int(D.y[D.tr].sum()), "eval_labels_read": False, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        **cfg}, ensure_ascii=False, indent=1), "utf-8")
    print(f"{name}: day5 AP {met['day5_ap']:.4f} hits@500 {met['day5_hits500']}/{met['day5_pos']} "
          f"iter {extra.get('best_iteration')} {met['sec']}s", flush=True)


def run_lgb(D: Data, name, seed, out, perm=None, b1: Path | None = None):
    t0 = time.perf_counter()
    fs, o = LGB["T03-rel"] if perm is not None else LGB[name]
    drop = set()
    for k in (o.get("drop") or "").split("+"):
        drop |= {"format": set(T.FORMAT_COLS), "time": set(T.TIME_COLS), "cum": set(T.CUM_COLS),
                 "src": set(T.src_identity_cols(D.cols)), "dst": set(T.dst_identity_cols(D.cols)), "pair": {c for c in D.cols if c.startswith("pair_")}, "": set()}[k]
    cols = [c for c in D.sets[fs] if c not in drop]
    X = D.X if len(cols) == len(D.cols) else D.X[:, [D.cols.index(c) for c in cols]]
    cat = None
    if o.get("ids"):
        s, d = D.ids()
        X = np.column_stack([X, s.astype(np.float32), d.astype(np.float32)])
        cols, cat = cols + ["src_node_id", "dst_node_id"], [len(cols), len(cols) + 1]
    if o.get("b1"):
        v = pl.DataFrame({"tx_id": D.tx}).join(pl.read_parquet(b1), on="tx_id", how="left", maintain_order="left")[B1]
        if v.is_null().any():
            raise RuntimeError("B1 값이 없는 거래")
        v = v.to_numpy().astype(np.float32)
        if o["b1"] == "shuffled":
            v = T.permute_labels(v, D.day, 7)
        X, cols = np.column_stack([X, v]), cols + [B1]
    tr = D.tr
    if o.get("train_days"):
        tr = tr[(D.day[tr] >= o["train_days"][0]) & (D.day[tr] <= o["train_days"][1])]
    ytr, yho = D.y[tr], D.y[D.ho]
    if perm is not None:
        ytr, yho = T.permute_labels(ytr, D.day[tr], perm), T.permute_labels(yho, D.day[D.ho], 1000 + perm)
    if o.get("neg"):
        i = negative_undersample(ytr, D.tx[tr], o["neg"], 42)
        tr, ytr = tr[i], ytr[i]
    spw = float((len(ytr) - ytr.sum()) / ytr.sum()) if o.get("spw") else None
    m = T.train_lgbm(X[tr], ytr, X[D.ho], yho, seed, cols, spw, bool(o.get("repo_stop")), cat)
    s_out = m.predict(X[D.out], raw_score=True, num_iteration=m.best_iteration_)
    imp = sorted(zip(cols, m.booster_.feature_importance("gain", iteration=m.best_iteration_).tolist()), key=lambda x: -x[1])
    tot = sum(v for _, v in imp) or 1.0
    ev = {k: [round(x, 6) for x in v] for k, v in m.evals_result_["valid_0"].items()}
    extra = {"best_iteration": int(m.best_iteration_), "stop_metric": list(ev), "gain_share": {c: round(v / tot, 5) for c, v in imp if v > 0},
             "curve_ap": ev["average_precision"]}
    rid = f"C08-perm{perm}_s{seed}" if perm is not None else f"{name}_s{seed}"
    save(D, out, rid, {"exp_id": "C08-perm" if perm is not None else name, "model": "lgbm", "seed": seed, "feature_set": fs,
                       "change": {"permute_seed": perm} if perm is not None else o, "n_features": len(cols), "features": cols,
                       "dropped": sorted(drop), "scale_pos_weight": spw, "n_train_used": int(len(tr)),
                       "params": T.LGBM_FIXED}, s_out, extra, t0)


def run_lodo(D: Data, out: Path):
    """학습일 하루를 빼고 나머지로 학습해 그 날을 맞힌다(day 5 는 day 1~4 로). 신호 유무 확인용 — 시간 순서를 지키지 않으므로 성능 주장에 쓰지 않는다."""
    import lightgbm as lgb
    p = {k: v for k, v in T.LGBM_FIXED.items() if k not in ("n_estimators", "early_stopping_rounds")}
    rows = []
    for fs in ("basic", "rel"):
        idx = [D.cols.index(c) for c in D.sets[fs]]
        for d in (1, 2, 3, 4, 5):
            te, tr = np.flatnonzero(D.day == d), np.flatnonzero((D.day <= 4) & (D.day != d))
            for sd in SEEDS:
                m = lgb.LGBMClassifier(n_estimators=LODO_ITER, random_state=sd, verbose=-1, n_jobs=T.N_JOBS, deterministic=True, force_row_wise=True, **p).fit(D.X[np.ix_(tr, idx)], D.y[tr])
                s = m.predict(D.X[np.ix_(te, idx)], raw_score=True)
                sel = selected_mask(s, D.tx[te], np.full(len(te), d), 500, "daily")
                rows.append({"feature_set": fs, "held_out_day": d, "seed": sd, "n": len(te), "pos": int(D.y[te].sum()),
                             "ap": float(average_precision_score(D.y[te], s)), "hits500": int(D.y[te][sel].sum())})
            print(rows[-1], flush=True)
    d = out / "T06-lodo"
    d.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(d / "lodo.csv")
    (d / "config.json").write_text(json.dumps({"exp_id": "T06-lodo", "iterations": LODO_ITER, "params": p,
                                               "data_version": D.man.get("data_version")}, ensure_ascii=False, indent=1), "utf-8")


def run_inject(D: Data, out: Path, col="log_amt_paid_usd"):
    """양성 대조: 양성 일부의 특성 하나를 +3sd 옮겨 이 파이프라인이 찾는지 본다(메모리 안에서만, 학습 1~3 · 조기 종료 4 · 채점 5)."""
    rows, j = [], D.cols.index(col)
    a, b, c = np.flatnonzero(D.day <= 3), np.flatnonzero(D.day == 4), np.flatnonzero(D.day == 5)
    sd = float(np.nanstd(D.X[a, j]))
    keep = D.X[:, j].copy()
    for frac in (0.0, 0.05, 0.2, 0.5):
        for seed in SEEDS:
            D.X[:, j] = keep
            pos = np.flatnonzero((D.y == 1) & (D.day <= 5))
            hit = np.random.default_rng(seed).random(len(pos)) < frac
            D.X[pos[hit], j] += 3 * sd
            m = T.train_lgbm(D.X[a], D.y[a], D.X[b], D.y[b], seed, D.cols)
            s = m.predict(D.X[c], raw_score=True, num_iteration=m.best_iteration_)
            sel = selected_mask(s, D.tx[c], np.full(len(c), 5), 500, "daily")
            rows.append({"injected_frac": frac, "feature": col, "shift": "+3sd", "seed": seed, "best_iteration": int(m.best_iteration_),
                         "n_injected_day5": int((D.day[pos[hit]] == 5).sum()), "day5_ap": float(average_precision_score(D.y[c], s)),
                         "day5_hits500": int(D.y[c][sel].sum()), "day5_pos": int(D.y[c].sum())})
        print(rows[-1], flush=True)
    D.X[:, j] = keep
    (out / "C14-inject").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(out / "C14-inject/lodo.csv")


def run_base(D: Data, name, out):
    t0 = time.perf_counter()
    ytr, extra, det = D.y[D.tr], {}, {}
    amt, fmt = D.col("log_amt_paid_usd"), D.col("payment_format_code")
    if name == "B01-amount":
        s = amt.astype(np.float64)
    elif name in ("B02-format", "B03-hour"):
        k = fmt if name == "B02-format" else D.col("hour")
        s = T.rate_table(k[D.tr], ytr, k)
        det["train_rate"] = {str(int(v)): [int((k[D.tr] == v).sum()), int(ytr[k[D.tr] == v].sum())] for v in np.unique(k[D.tr])}
        det["note"] = "점수 종류가 적어 동점이 많다. 상위 K 를 tx_id 순으로 자르면 적중이 부풀 수 있다(원본 줄 순서에 정답 정보가 있음)"
    elif name in ("B04-srcfreq", "B05-dstfreq"):
        c = "src_out_cnt_1440m" if name == "B04-srcfreq" else "dst_in_cnt"
        v = np.nan_to_num(D.col(c), nan=0.0)
        s, sg = T.signed_by_train(v[D.tr], ytr, v)
        det.update(column=c, direction=sg)
    elif name == "B06-fmtamt":
        q = np.quantile(amt[D.tr], np.linspace(0, 1, 11)[1:-1])
        k = fmt * 100 + np.searchsorted(q, amt, side="right")
        s = T.rate_table(k[D.tr], ytr, k, prior_n=50)
        det.update(amount_deciles=q.tolist(), prior_n=50)
    elif name == "C09-acctlookup":
        src, dst = D.ids()
        s = T.rate_table(src[D.tr], ytr, src, 20) + T.rate_table(dst[D.tr], ytr, dst, 20)
        det["note"] = "송신 · 수취 계좌별 학습일 양성률(평활 20)의 합. 기억만으로 얻는 성능, 채택 대상 아님"
    elif name == "B07-logreg":
        from sklearn.linear_model import LogisticRegression
        cats = [c for c in D.g["categorical"] if c in D.cols]
        fit = FitStats.fit(D.X[D.tr], D.cols, cats, D.day[D.tr])
        Z = fit.scaler.transform(D.X)
        num = [j for j, c in enumerate(D.cols) if c not in cats]
        P = [Z[:, num]] + [(D.X[:, [D.cols.index(c)]] == fit.vocab[c][None, :]).astype(np.float32) for c in cats]
        mi = [j for j in num if fit.has_nan[D.cols[j]]]
        P.append(np.isnan(D.X[:, mi]).astype(np.float32))
        Z = np.concatenate(P, axis=1)
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(Z[D.tr], ytr)
        s = lr.decision_function(Z)
        extra["n_iter"] = int(lr.n_iter_[0])
        det.update(C=1.0, fit_days=fit.days, n_inputs=Z.shape[1])
    save(D, out, name, {"exp_id": name, "model": "baseline", "seed": None, "detail": det}, s[D.out], extra, t0)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/wk1212")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--b1", type=Path)
    a = ap.parse_args()
    D = Data(a.data)
    print(json.dumps({"data_version": D.man.get("data_version"), "n_train": len(D.tr), "pos_train": int(D.y[D.tr].sum()),
                      "n_day5": len(D.ho), "pos_day5": int(D.y[D.ho].sum()), "n_score": len(D.out),
                      "sets": {k: len(v) for k, v in D.sets.items()}}, ensure_ascii=False), flush=True)
    want = a.only or [*BASE, *[k for k in LGB if not k.startswith(("E7", "N1"))], "C08-perm", "T06-lodo", "C14-inject"]
    jobs = []
    for n in want:
        if n in BASE:
            jobs.append((n, lambda n=n: run_base(D, n, a.out)))
        elif n == "C14-inject":
            jobs.append((n, lambda: run_inject(D, a.out)))
        elif n == "T06-lodo":
            jobs.append((n, lambda: run_lodo(D, a.out)))
        elif n == "C08-perm":
            jobs += [(f"C08-perm{p}_s42", lambda p=p: run_lgb(D, None, 42, a.out, perm=p)) for p in range(PERM)]
        elif n in LGB:
            jobs += [(f"{n}_s{s}", lambda n=n, s=s: run_lgb(D, n, s, a.out, b1=a.b1)) for s in SEEDS]
        else:
            sys.exit(f"모르는 실험: {n}")
    for rid, fn in jobs:
        if (a.out / rid / "train_metrics.json").exists() or (a.out / rid / "lodo.csv").exists():
            print(f"{rid}: 이미 있음(건너뜀)", flush=True)
            continue
        fn()
        gc.collect()


if __name__ == "__main__":
    main()
