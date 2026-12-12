"""모든 실행이 끝난 뒤 평가일 day 6~7을 한 번에 채점한다(지표는 bank_view.evaluate_bank).

사용: PYTHONPATH=src python scripts/bank070/eval_tabular.py --data <A 폴더> --runs outputs/wk1212 --csv <HI-Small_Trans.csv>
      --tables <표 폴더> [--prefix 012_] [--posthoc]
- 실행 목록과 점수 파일 해시를 EVAL_LOCK.json 에 남긴다. 이미 있으면 멈추고, 새 실행을 더 채점하려면 --posthoc(사후 분석 표시).
결과: 표 폴더에 metrics_runs · summary · diffs · mcnemar · curves · subsets · power · perm · day5_vs_eval .csv,
      실행 폴더에 metrics.json · manifest.json(INTERFACE §7-3 형식 검증 통과)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import binomtest, norm, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye import bank_view as bv  # noqa: E402
from whiteeye.baselines import bank070 as T  # noqa: E402
from whiteeye.evaluate import ap_auc, selected_mask  # noqa: E402
from whiteeye.utils import sha256_file  # noqa: E402

KS = (50, 100, 200, 500, 1000)
K = 500
PRIMARY = [("T02-hist", "T01-basic"), ("T03-rel", "T02-hist"), ("T03-rel", "T01-basic")]
EXPLORE = [(x, "T03-rel") for x in ("T03-repostop", "T04-spw", "T05-neg20", "C01-noformat", "C02-notime", "C03-nocum", "C04-notimecum",
                                    "C05-nosrc", "C06-noformatsrc", "C07-id", "C11-nodst", "C12-nosrcdst", "C13-day4only", "E7-b1", "E7-b1shuf")]
EXPLORE += [("E7-b1", "E7-b1shuf"), ("T03-rel", "B07-logreg"), ("T03-rel", "B02-format"), ("T03-rel", "B06-fmtamt")]


def holm(p):
    o, m, out, run = np.argsort(p), len(p), np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        out[i] = min(run, 1.0)
    return out


def day_rank(s, day):
    """날짜 안 백분위 순위(1 = 최고, 동점은 평균 순위). 시드 평균 점수를 만들 때 쓴다.

    동점을 tx_id 로 나누면 원본 줄 순서에 있는 정답 정보가 순위에 섞인다.
    12/12 첫 채점표의 seed_avg_rank_ap 는 tx_id 로 나눈 값이다(012 기준 C06 0.510 → 0.485, C12 0.148 → 0.113, T01 0.084 → 0.078).
    """
    r = np.empty(len(s))
    for d in np.unique(day):
        i = np.flatnonzero(day == d)
        r[i] = 1 - (rankdata(-s[i]) - 1) / len(i)
    return r


def power_table(nd, ap_null, hit_null, n_sim=2000, seed=1):
    """양성 점수가 N(d,1), 음성이 N(0,1)인 가상 모델을 얼마나 자주 무작위와 구분하나(단측 5%)."""
    rng = np.random.default_rng(seed)
    crit_ap = float(np.quantile(ap_null, 0.95))
    tail = np.cumsum(hit_null[::-1])[::-1]
    crit_h = int(np.flatnonzero(tail <= 0.05)[0])
    n, p = sum(a for a, _ in nd), sum(b for _, b in nd)
    rows = []
    for d in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5):
        aps, hs = [], []
        for _ in range(n_sim):
            # 음성 점수를 다 뽑지 않고, 양성 점수들로 나뉜 구간별 음성 수를 다항분포로 뽑는다(분포는 같음)
            ps = rng.normal(d, size=p)
            o = np.argsort(-ps)
            dd = np.repeat(np.arange(len(nd)), [b for _, b in nd])[o]
            edge = np.r_[0.0, norm.sf(ps[o]), 1.0]
            tot, H = np.zeros(p), 0
            for i, (nn, pp) in enumerate(nd):
                above = np.cumsum(rng.multinomial(nn - pp, np.diff(edge)))[:p]
                tot += above
                m = dd == i
                H += int((above[m] + np.arange(1, m.sum() + 1) <= K).sum())
            aps.append(np.mean(np.arange(1, p + 1) / (tot + np.arange(1, p + 1))))
            hs.append(H)
        rows.append({"d": d, "roc_auc": float(norm.cdf(d / np.sqrt(2))), "mean_ap": float(np.mean(aps)), "mean_hits500": float(np.mean(hs)),
                     "mean_recall500": float(np.mean(hs) / p), "power_ap": float(np.mean(np.array(aps) > crit_ap)),
                     "power_hits500": float(np.mean(np.array(hs) >= crit_h)), "crit_ap": crit_ap, "crit_hits": crit_h, "n": n, "pos": p})
    return pl.DataFrame(rows)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    for x in ("data", "runs", "csv", "tables"):
        ap.add_argument(f"--{x}", type=Path, required=True)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--posthoc", action="store_true")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    man = json.loads((a.data / "manifest.json").read_text("utf-8"))
    bank = man["bank_id"]
    runs = sorted(d for d in a.runs.iterdir() if (d / "scores.parquet").exists() and (d / "train_metrics.json").exists())
    lockf = a.runs / "EVAL_LOCK.json"
    lock = json.loads(lockf.read_text("utf-8")) if lockf.exists() else None
    if lock and not a.posthoc:
        sys.exit("이미 평가했음. 더 채점하려면 --posthoc (사후 분석으로 표시됨)")
    hashes = {d.name: sha256_file(d / "scores.parquet") for d in runs}
    if lock:
        ch = [k for k, v in lock["runs"].items() if hashes.get(k) != v]
        if ch:
            sys.exit(f"첫 평가 뒤 점수 파일이 바뀜: {ch}")
        lock.setdefault("posthoc", {}).update({k: v for k, v in hashes.items() if k not in lock["runs"]})
    else:
        lock = {"evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "data_version": man["data_version"], "bank_id": bank, "runs": hashes}
    lockf.write_text(json.dumps(lock, ensure_ascii=False, indent=1), "utf-8")
    ph = set(lock.get("posthoc", {}))

    cand = bv.bank_candidates(bv.read_raw_bank_columns(a.csv), bank, range(1, 8))
    ev = cand.filter(pl.col("day") >= 6).sort("tx_id")
    iss = bv.check_candidate_counts(cand, bv.RECORDED_POSITIVES[bank])
    y, day, tx = ev["is_laundering"].to_numpy(), ev["day"].to_numpy(), ev["tx_id"].to_numpy()
    nd = [(int((day == d).sum()), int(y[day == d].sum())) for d in (6, 7)]
    n, p = len(y), int(y.sum())
    print(f"[{bank}] 후보 {n} 양성 {p} 일별 {nd} 기록 대조 {iss or '일치'}", flush=True)
    hn = T.random_hits_dist(nd, K)
    an = np.sort(T.random_ap_sims(n, p, 20000))
    p_hit = lambda h: float(hn[int(np.ceil(h)):].sum())                       # noqa: E731
    p_ap = lambda v: float((1 + len(an) - np.searchsorted(an, v)) / (1 + len(an)))  # noqa: E731
    cdf = np.cumsum(hn)
    rnd = {"ap": float(an.mean()), "ap_lo": float(np.quantile(an, .025)), "ap_hi": float(np.quantile(an, .975)), "hits500": float((hn * np.arange(len(hn))).sum()),
           "hits_lo": int(np.searchsorted(cdf, .025)), "hits_hi": int(np.searchsorted(cdf, .975)), "prevalence": p / n}
    rnd_k = {k: float((T.random_hits_dist(nd, k) * np.arange(p + 1)).sum()) for k in KS}
    a.tables.mkdir(parents=True, exist_ok=True)
    out = lambda name: a.tables / f"{a.prefix}{name}.csv"                     # noqa: E731

    S, rows, meta = {}, [], {}
    for d in runs:
        cfg, tm = (json.loads((d / f).read_text("utf-8")) for f in ("config.json", "train_metrics.json"))
        sc = pl.read_parquet(d / "scores.parquet")
        sc = sc.filter(pl.col("tx_id").is_in(ev["tx_id"].implode()))
        scen = "B1" if cfg["exp_id"] == "E7-b1" else "A"
        m = bv.evaluate_bank(cand, sc, bank=bank, scenario=scen, model_id=cfg["exp_id"], run_id=d.name, ks=KS)
        mf = {"run_id": d.name, "bank_id": bank, "scenario": scen, "model_id": cfg["exp_id"], "data_version": cfg["data_version"],
              "split_version": "common_v1", "model_version": d.name, "feature_set": str(cfg.get("feature_set", "baseline")),
              "seeds": [cfg["seed"]] if cfg.get("seed") is not None else [], "training_scope": f"bank {bank} 9/2~5", "evaluation_scope": f"bank {bank} 9/7~8",
              "candidate_count": n, "status": "preliminary", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "notes": "임시 검증용(wk1212). " + ("사후 분석" if d.name in ph else "")}
        bad = bv.validate_results(mf, m)
        if bad:
            raise RuntimeError(bad)
        (d / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), "utf-8")
        (d / "manifest.json").write_text(json.dumps(mf, ensure_ascii=False, indent=1), "utf-8")
        s = ev.select("tx_id").join(sc, on="tx_id", how="left", maintain_order="left")["score"].to_numpy()
        S[d.name], meta[d.name] = s, cfg
        r = {(x["day"], x["k"]): x for x in m}
        al, d7, d8 = r[("all", K)], r[("2022-09-07", K)], r[("2022-09-08", K)]
        ties = []
        for dd in (6, 7):
            x = np.sort(s[day == dd])[::-1]
            ties.append(int((x == x[min(K, len(x)) - 1]).sum()))
        rows.append({"run_id": d.name, "exp_id": cfg["exp_id"], "seed": cfg.get("seed"), "n_features": cfg.get("n_features"), "day5_ap": tm["day5_ap"],
                     "day5_hits500": tm["day5_hits500"], "best_iteration": tm.get("best_iteration"), "ap": al["ap"], "ap_0907": d7["ap"], "ap_0908": d8["ap"],
                     "roc_auc": ap_auc(y, s)["roc_auc"], "recall500": al["recall_at_k"], "precision500": al["precision_at_k"], "hits500": al["n_tp"],
                     "hits500_0907": d7["n_tp"], "hits500_0908": d8["n_tp"], **{f"hits{k}": r[("all", k)]["n_tp"] for k in KS if k != K},
                     "p_ap_vs_random": p_ap(al["ap"]), "p_hits_vs_random": p_hit(al["n_tp"]), "unique_scores": int(len(np.unique(s))),
                     "ties_at_k_0907": ties[0], "ties_at_k_0908": ties[1], "random_tie_hits500": T.expected_hits_random_ties(y, s, day, K),
                     "sec": tm["sec"], "process_peak_mb": tm["process_peak_mb"], "posthoc": d.name in ph, "data_version": cfg["data_version"]})
    R = pl.DataFrame(rows, infer_schema_length=None)
    R.write_csv(out("metrics_runs"))

    # 부트스트랩: 같은 추출을 모든 모델에 쓴다
    exps = {}
    for k, c in meta.items():
        exps.setdefault(c["exp_id"], []).append(k)
    W = T.day_bootstrap_weights(day, a.boot, 2026)
    rng = np.random.default_rng(9)
    rs = {f"random{i}": rng.random(n) for i in range(20)}
    B = {}
    t0 = time.time()
    for k, s in {**S, **rs}.items():
        bm = T.BootMetric(y, s, day, tx, K)
        B[k] = np.array([(bm.ap(w), bm.hits(w)) for w in W])
    P_b = W.astype(np.float32) @ y.astype(np.float32)
    print(f"부트스트랩 {len(B)}개 점수 {time.time() - t0:.0f}s", flush=True)
    cover = np.mean([np.quantile(B[k][:, 0], .025) <= p / n <= np.quantile(B[k][:, 0], .975) for k in rs])
    ens = {e: (np.mean([day_rank(S[k], day) for k in ks], axis=0) if len(ks) > 1 else S[ks[0]]) for e, ks in exps.items() if e != "C08-perm"}
    sel = {e: selected_mask(s, tx, day, K, "daily") & (y == 1) for e, s in ens.items()}
    summ = []
    for e, ks in exps.items():
        g = R.filter(pl.col("exp_id") == e)
        b = np.mean([B[k] for k in ks], axis=0)
        q = lambda v: [float(x) for x in np.nanquantile(v, [.025, .975])]    # noqa: E731
        ea = ap_auc(y, ens[e])["average_precision"] if e in ens else None
        eh = int(sel[e].sum()) if e in ens else None
        summ.append({"exp_id": e, "n_runs": len(ks), "day5_ap_mean": g["day5_ap"].mean(), "ap_mean": g["ap"].mean(), "ap_min": g["ap"].min(), "ap_max": g["ap"].max(),
                     "ap_ci_lo": q(b[:, 0])[0], "ap_ci_hi": q(b[:, 0])[1], "ap_0907": g["ap_0907"].mean(), "ap_0908": g["ap_0908"].mean(), "roc_auc": g["roc_auc"].mean(),
                     "recall500_mean": g["recall500"].mean(), "recall500_ci_lo": q(b[:, 1] / P_b)[0], "recall500_ci_hi": q(b[:, 1] / P_b)[1],
                     "precision500_mean": g["precision500"].mean(), "hits500_mean": g["hits500"].mean(), "hits500_min": g["hits500"].min(), "hits500_max": g["hits500"].max(),
                     "seed_avg_rank_ap": ea, "seed_avg_rank_hits500": eh, "p_ap_vs_random": p_ap(ea) if ea is not None else None,
                     "p_hits_vs_random": p_hit(eh) if eh is not None else None, "day5_hits500_mean": g["day5_hits500"].mean(),
                     "best_iteration_mean": g["best_iteration"].mean() if g["best_iteration"].dtype.is_numeric() else None,
                     "sec_mean": g["sec"].mean(), "posthoc": bool(g["posthoc"].any())})
    summ.append({"exp_id": "B00-random", "n_runs": 0, "ap_mean": rnd["ap"], "ap_ci_lo": rnd["ap_lo"], "ap_ci_hi": rnd["ap_hi"], "roc_auc": 0.5,
                 "recall500_mean": rnd["hits500"] / p, "recall500_ci_lo": rnd["hits_lo"] / p, "recall500_ci_hi": rnd["hits_hi"] / p,
                 "precision500_mean": rnd["hits500"] / (K * 2), "hits500_mean": rnd["hits500"], "hits500_min": rnd["hits_lo"], "hits500_max": rnd["hits_hi"], "posthoc": False})
    pl.DataFrame(summ, infer_schema_length=None).sort("exp_id").write_csv(out("summary"))

    dr = []
    for kind, pairs in (("primary", PRIMARY), ("explore", EXPLORE)):
        for e, f in pairs:
            if e not in exps or f not in exps:
                continue
            db = np.mean([B[k] for k in exps[e]], axis=0) - np.mean([B[k] for k in exps[f]], axis=0)
            ga, gb = R.filter(pl.col("exp_id") == e), R.filter(pl.col("exp_id") == f)
            b01, b10 = int((sel[e] & ~sel[f]).sum()), int((sel[f] & ~sel[e]).sum())
            lo, hi = np.quantile(db[:, 0], [.025, .975])
            rl, rh = np.quantile(db[:, 1] / P_b, [.025, .975])
            dr.append({"kind": kind, "model": e, "versus": f, "ap_diff": ga["ap"].mean() - gb["ap"].mean(), "ap_diff_lo": float(lo), "ap_diff_hi": float(hi),
                       "p_ap_boot_2s": float(min(1, 2 * min((db[:, 0] <= 0).mean(), (db[:, 0] >= 0).mean()) + 1 / a.boot)),
                       "recall500_diff": ga["recall500"].mean() - gb["recall500"].mean(), "recall500_diff_lo": float(rl), "recall500_diff_hi": float(rh),
                       "hits500_diff": ga["hits500"].mean() - gb["hits500"].mean(), "only_model": b01, "only_versus": b10, "both": int((sel[e] & sel[f]).sum()),
                       "p_mcnemar": float(binomtest(b01, b01 + b10, 0.5).pvalue) if b01 + b10 else 1.0})
    d_ = pl.DataFrame(dr)
    pr = d_.filter(pl.col("kind") == "primary")
    h1, h2 = holm(pr["p_ap_boot_2s"].to_numpy()), holm(pr["p_mcnemar"].to_numpy())
    pad = [None] * (d_.height - pr.height)
    d_.with_columns(pl.Series("p_ap_holm", [*h1, *pad]), pl.Series("p_mcnemar_holm", [*h2, *pad])).write_csv(out("diffs"))

    pl.DataFrame([{"exp_id": e, "k_per_day": k, "hits_mean": R.filter(pl.col("exp_id") == e)[f"hits{k}"].mean(), "recall": R.filter(pl.col("exp_id") == e)[f"hits{k}"].mean() / p,
                   "precision": R.filter(pl.col("exp_id") == e)[f"hits{k}"].mean() / sum(min(k, x) for x, _ in nd), "random_hits": rnd_k[k]}
                  for e in exps for k in KS]).write_csv(out("curves"))

    # 부분 평가: 학습 · 내부 검증에서 양성이던 수취 계좌 제외, 지급 방식별, ACH 여부, 방향
    e_ = pl.read_parquet(a.data / "edges.parquet", columns=["tx_id", "day", "src", "dst", "payment_format_code"]).with_columns(pl.col("tx_id").cast(pl.Int64))
    vocab = json.loads((a.data / "feature_groups.json").read_text("utf-8"))["category_vocab"]["payment_format"]
    lb = cand.select("tx_id", pl.col("is_laundering").alias("y"))
    past = e_.filter(pl.col("day").is_between(1, 5)).join(lb, on="tx_id")
    posd, seen = past.filter(pl.col("y") == 1)["dst"].unique(), e_.filter(pl.col("day") <= 5)["dst"].unique()
    E = ev.join(e_.select("tx_id", "src", "dst", pl.col("payment_format_code").replace_strict(dict(enumerate(vocab)), default="미지").alias("fmt")), on="tx_id", how="left", maintain_order="left")
    subs = {"전체": pl.lit(True), "수취 계좌가 과거 양성 아님": ~pl.col("dst").is_in(posd.implode()), "수취 계좌가 과거 양성": pl.col("dst").is_in(posd.implode()),
            "처음 보는 수취 계좌(day 0~5 없음)": ~pl.col("dst").is_in(seen.implode()), "비ACH": pl.col("fmt") != "ACH", "ACH": pl.col("fmt") == "ACH",
            **{f"지급 방식 {v}": pl.col("fmt") == v for v in vocab}, "방향 보냄": pl.col("direction") == 1, "방향 받음": pl.col("direction") == 2}
    sr = []
    for nm, ex in subs.items():
        c = E.filter(ex)
        P = int(c["is_laundering"].sum() or 0)
        if not c.height:
            sr.append({"subset": nm, "exp_id": "-", "n": 0, "pos": 0})
            continue
        i = np.flatnonzero(np.isin(tx, c["tx_id"].to_numpy()))
        for e, ks in exps.items():
            if e == "C08-perm":
                continue
            v = []
            for k in ks:
                if P:
                    m = [z for z in bv.evaluate_bank(c, pl.DataFrame({"tx_id": tx[i], "score": S[k][i]}), bank=bank, scenario="A", model_id=e, run_id=k) if z["day"] == "all"][0]
                    g = selected_mask(S[k], tx, day, K, "daily")
                    v.append((m["ap"], m["n_tp"], int((g[i] & (y[i] == 1)).sum()), int(g[i].sum())))
            v = np.array(v, float).mean(axis=0) if v else [None] * 4
            sr.append({"subset": nm, "exp_id": e, "n": c.height, "pos": P, "ap_within": v[0], "random_ap": P / c.height, "hits500_within": v[1],
                       "hits_in_overall_top500": v[2], "rows_in_overall_top500": v[3]})
    pl.DataFrame(sr, infer_schema_length=None).write_csv(out("subsets"))

    pw = power_table(nd, an, hn)
    pw.write_csv(out("power"))
    pm = R.filter(pl.col("exp_id") == "C08-perm")
    t3 = R.filter((pl.col("exp_id") == "T03-rel") & (pl.col("seed") == 42))
    perm = {}
    if pm.height and t3.height:
        for c in ("ap", "day5_ap", "hits500", "roc_auc"):
            o = float(t3[c][0])
            perm[c] = {"observed_T03_s42": o, "perm_mean": float(pm[c].mean()), "perm_min": float(pm[c].min()), "perm_max": float(pm[c].max()),
                       "p": float((1 + (pm[c].to_numpy() >= o).sum()) / (1 + pm.height))}
    lg = R.filter(~pl.col("exp_id").is_in(["C08-perm", "C07-id"]))
    sp = spearmanr(lg["day5_ap"].to_numpy(), lg["ap"].to_numpy())
    info = {"bank_id": bank, "data_version": man["data_version"], "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "candidate_check": iss or "일치", "n": n, "pos": p, "daily": nd,
            "random": rnd, "random_hits_by_k": rnd_k, "perm_T03": perm, "day5_vs_eval_spearman": [float(sp.statistic), float(sp.pvalue), lg.height],
            "boot_random_ap_ci_contains_prevalence": float(cover), "boot_random_ap_mean_over_prevalence": float(np.mean([B[k][:, 0].mean() for k in rs]) / (p / n)), "boot": a.boot}
    (a.tables / f"{a.prefix}eval_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf-8")
    pl.DataFrame({"tx_id": tx, "day": day, **{f"rank_{e}": s for e, s in ens.items()}}).write_parquet(a.runs / "seed_avg_rank_scores.parquet")
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
