"""A 대 A+B1: 같은 LightGBM 설정 · 시드로 학습하고 개발용 평가 9/7~8을 짝지어 비교한다.

사용: PYTHONPATH=src python -B scripts/bank070/run_ab1.py --data <070 A 폴더> --b1 <b1.parquet> --check <b1_check.json> --csv <HI-Small_Trans.csv>
      --source official|temp --out outputs/day1214/ab1_<source> --tables <표 폴더> [--seeds 42 43 44 45 46] [--boot 2000]
- 세 갈래: A(T03: 거래+이력+관계) / A+B1 / A+날짜 안에서 섞은 B1(열 수만 같은 대조). 입력은 B1 한 열만 다르다.
- 주 비교 = 9/6 AP 조기 종료(최대 600그루, 인내 80). 보조 = 100그루 고정. 070은 조기 종료가 1~100여 그루 사이에서 갈려
  B1 효과와 학습량 차이가 섞이므로, 주말 교차 확인에 이미 쓴 100그루(run_tabular.LODO_ITER)를 결과를 보기 전에 정했다.
- 설정을 고르지 않는다. 주 지표 = 이틀 합 AP, 시드 평균의 차이와 짝 부트스트랩 95% 구간(거래만 · 거래+시드).
- 공식 B1은 check_b1_official.py 의 FAIL 이 0이고 파일 해시가 같을 때만 돈다. 임시와 공식은 출력 폴더와 표 이름이 다르다.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]
from run_tabular import LODO_ITER, Data, day5  # noqa: E402
from whiteeye import bank_view as bv  # noqa: E402
from whiteeye.baselines import bank070 as T  # noqa: E402
from whiteeye.evaluate import ap_auc, selected_mask  # noqa: E402
from whiteeye.utils import sha256_file  # noqa: E402

OFFICIAL, K = "b1_recv_uniq_senders_24h", 500
ARMS = ("A", "A+B1", "A+B1섞음")
MODES = {"조기종료": None, "고정100": LODO_ITER}


def fit(D, X, cols, seed, n_fix):
    if n_fix is None:
        m = T.train_lgbm(X[D.tr], D.y[D.tr], X[D.ho], D.y[D.ho], seed, cols)
        it = int(m.best_iteration_)
    else:
        import lightgbm as lgb
        p = {k: v for k, v in T.LGBM_FIXED.items() if k not in ("n_estimators", "early_stopping_rounds")}
        m = lgb.LGBMClassifier(n_estimators=n_fix, random_state=seed, verbose=-1, n_jobs=T.N_JOBS, deterministic=True, force_row_wise=True, **p).fit(
            X[D.tr], D.y[D.tr], feature_name=list(cols))
        it = n_fix
    g = m.booster_.feature_importance("gain", iteration=it)
    return m.predict(X[D.out], raw_score=True, num_iteration=it), it, {c: float(v / max(g.sum(), 1e-12)) for c, v in zip(cols, g)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    for x in ("data", "b1", "check", "csv", "out", "tables"):
        ap.add_argument(f"--{x}", type=Path, required=True)
    ap.add_argument("--source", choices=("official", "temp"), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46]), ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    if a.source not in a.out.name:
        sys.exit("출력 폴더 이름에 official 또는 temp 를 넣어 결과가 섞이지 않게 한다")
    ck = json.loads(a.check.read_text("utf-8"))
    h = sha256_file(a.b1)
    if ck["temp"] != (a.source == "temp") or sha256_file(Path(ck["b1_file"])) != h or any(r["판정"] == "FAIL" for r in ck["결과"]):
        sys.exit("검사 결과가 이 파일 것이 아니거나 FAIL 이 있음")
    t0 = time.time()
    D = Data(a.data)
    b = pl.read_parquet(a.b1).select(pl.col("tx_id").cast(pl.Int64), OFFICIAL)
    v = pl.DataFrame({"tx_id": D.tx}).join(b, on="tx_id", how="left", maintain_order="left", validate="1:1")[OFFICIAL]
    if v.null_count():
        sys.exit(f"B1 값이 없는 거래 {v.null_count()}건")
    v = v.to_numpy().astype(np.float32)
    col = {"A+B1": v, "A+B1섞음": T.permute_labels(v, D.day, 7)}
    bank, S, log = D.man["bank_id"], {}, []
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "run.json").write_text(json.dumps({"b1_source": a.source, "b1_sha256": h, "data_version": D.man["data_version"], "features_sha256": sha256_file(a.data / "features.parquet"), "bank_id": bank,
        "seeds": a.seeds, "params": T.LGBM_FIXED, "modes": MODES, "train_days": [1, 4], "early_stop_day": 5, "eval_days": [6, 7], "n_features_A": len(D.cols), "added": [OFFICIAL],
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "note": "9/7~8은 이미 여러 번 본 개발용 평가 구간"}, ensure_ascii=False, indent=1), "utf-8")
    for arm in ARMS:
        X = D.X if arm == "A" else np.column_stack([D.X, col[arm]])
        cols = list(D.cols) + ([] if arm == "A" else [OFFICIAL])
        for mode, n in MODES.items():
            for sd in a.seeds:
                f = a.out / f"{arm}_{mode}_s{sd}.parquet"
                t = time.time()
                s, it, g = fit(D, X, cols, sd, n)
                pl.DataFrame({"tx_id": D.tx[D.out], "score": s}).write_parquet(f)
                S[arm, mode, sd] = s[D.day[D.out] >= 6]
                log.append({"arm": arm, "mode": mode, "seed": sd, "trees": it, "b1_gain": g.get(OFFICIAL), "b1_gain_rank": None if arm == "A" else 1 + sum(x > g[OFFICIAL] for x in g.values()),
                            "n_features": len(cols), **day5(D, np.asarray(s, np.float64)), "sec": round(time.time() - t, 1)})
                print(log[-1], flush=True)
        del X
    # ---- 평가(학습이 모두 끝난 뒤에만 9/7~8 라벨을 읽는다)
    cand = bv.bank_candidates(bv.read_raw_bank_columns(a.csv), bank, range(1, 8))
    iss = bv.check_candidate_counts(cand, bv.RECORDED_POSITIVES[bank])
    ev = cand.filter(pl.col("day") >= 6).sort("tx_id")
    y, day, tx = ev["is_laundering"].to_numpy(), ev["day"].to_numpy(), ev["tx_id"].to_numpy()
    o = D.day[D.out] >= 6
    if iss or not (D.tx[D.out][o] == tx).all():
        sys.exit(f"평가 후보 불일치 {iss}")
    nd = [(int((day == d).sum()), int(y[day == d].sum())) for d in (6, 7)]
    n, p = len(y), int(y.sum())
    hn, an = T.random_hits_dist(nd, K), T.random_ap_sims(n, p, 20000)
    cdf = np.cumsum(hn)
    W = T.day_bootstrap_weights(day, a.boot, 2026)
    Pb = W.astype(np.float32) @ y.astype(np.float32)
    B, rows, sel = {}, [], {}
    for i, (k, s) in enumerate(S.items()):
        arm, mode, sd = k
        m = bv.evaluate_bank(cand, pl.DataFrame({"tx_id": tx, "score": s}), bank=bank, scenario="B1" if arm == "A+B1" else "A", model_id=arm, run_id=f"{arm}_{mode}_s{sd}", ks=(50, K))
        r = {(x["day"], x["k"]): x for x in m}
        bm = T.BootMetric(y, s, day, tx, K)
        B[k] = np.array([(bm.ap(w), bm.hits(w)) for w in W])
        sel[k] = selected_mask(s, tx, day, K, "daily") & (y == 1)
        x = r["all", K]
        assert abs(bm.ap(np.ones(n, np.uint8)) - x["ap"]) < 1e-12
        rows.append({**log[i], "ap": x["ap"], "ap_0907": r["2022-09-07", K]["ap"], "ap_0908": r["2022-09-08", K]["ap"], "roc_auc": ap_auc(y, s)["roc_auc"], "recall500": x["recall_at_k"], "precision500": x["precision_at_k"],
                     "hits500": x["n_tp"], "hits500_0907": r["2022-09-07", K]["n_tp"], "hits500_0908": r["2022-09-08", K]["n_tp"], "hits50": r["all", 50]["n_tp"], "hits500_random_ties": T.expected_hits_random_ties(y, s, day, K),
                     "unique_scores": len(np.unique(s)), "p_ap_vs_random": float((1 + (an >= x["ap"]).sum()) / (1 + len(an))), "p_hits_vs_random": float(hn[int(x["n_tp"]):].sum()), "b1_source": a.source})
    R = pl.DataFrame(rows, infer_schema_length=None)
    q = lambda z: [float(c) for c in np.quantile(z, [.025, .975])]  # noqa: E731
    rng, ns = np.random.default_rng(7), len(a.seeds)
    pick = rng.integers(0, ns, (a.boot, ns))
    summ, diff = [], []
    for mode in MODES:
        st = {arm: np.stack([B[arm, mode, sd] for sd in a.seeds]) for arm in ARMS}         # 시드 × 부트 × (AP, 적중)
        for arm in ARMS:
            g = R.filter((pl.col("arm") == arm) & (pl.col("mode") == mode))
            z = st[arm].mean(0)
            summ.append({"학습": mode, "입력": arm, "시드수": ns, "AP": g["ap"].mean(), "AP_최소": g["ap"].min(), "AP_최대": g["ap"].max(), "AP_95%하한": q(z[:, 0])[0], "AP_95%상한": q(z[:, 0])[1], "Recall@500": g["recall500"].mean(),
                         "Precision@500": g["precision500"].mean(), "발견(이틀)": g["hits500"].mean(), "발견_시드별": "/".join(map(str, g["hits500"].to_list())), "발견_동점무작위기대": g["hits500_random_ties"].mean(), "발견@50": g["hits50"].mean(),
                         "ROC_AUC": g["roc_auc"].mean(), "9/6_AP": g["day5_ap"].mean(), "트리수": "/".join(map(str, g["trees"].to_list())), "B1_gain비중": g["b1_gain"].mean()})
        summ.append({"학습": mode, "입력": "무작위", "시드수": 0, "AP": float(an.mean()), "AP_95%하한": q(an)[0], "AP_95%상한": q(an)[1], "Recall@500": float((hn * np.arange(len(hn))).sum() / p), "Precision@500": float((hn * np.arange(len(hn))).sum() / (2 * K)),
                     "발견(이틀)": float((hn * np.arange(len(hn))).sum()), "발견_시드별": f"95% {int(np.searchsorted(cdf, .025))}~{int(np.searchsorted(cdf, .975))}", "ROC_AUC": .5})
        for x, c in (("A+B1", "A"), ("A+B1", "A+B1섞음"), ("A+B1섞음", "A")):
            d = st[x] - st[c]
            dm, ds = d.mean(0), np.stack([d[pick[b_], b_].mean(0) for b_ in range(a.boot)])
            per = [R.filter((pl.col("mode") == mode) & (pl.col("seed") == sd) & (pl.col("arm") == x))["ap"][0] - R.filter((pl.col("mode") == mode) & (pl.col("seed") == sd) & (pl.col("arm") == c))["ap"][0] for sd in a.seeds]
            hd = [int(sel[x, mode, sd].sum() - sel[c, mode, sd].sum()) for sd in a.seeds]
            diff.append({"학습": mode, "비교": f"{x} − {c}", "AP차": float(np.mean(per)), "AP차_거래부트_하한": q(dm[:, 0])[0], "AP차_거래부트_상한": q(dm[:, 0])[1], "AP차_거래+시드_하한": q(ds[:, 0])[0], "AP차_거래+시드_상한": q(ds[:, 0])[1],
                         "AP차_시드별": " / ".join(f"{z:+.5f}" for z in per), "Recall@500차": float(np.mean(hd) / p), "Recall차_거래+시드_하한": q(ds[:, 1] / Pb)[0], "Recall차_거래+시드_상한": q(ds[:, 1] / Pb)[1], "발견차_시드별": " / ".join(f"{z:+d}" for z in hd),
                         "시드별_새로찾은양성": "/".join(str(int((sel[x, mode, sd] & ~sel[c, mode, sd]).sum())) for sd in a.seeds), "시드별_놓친양성": "/".join(str(int((sel[c, mode, sd] & ~sel[x, mode, sd]).sum())) for sd in a.seeds)})
    a.tables.mkdir(parents=True, exist_ok=True)
    for nm, t in (("runs", R), ("summary", pl.DataFrame(summ, infer_schema_length=None)), ("diffs", pl.DataFrame(diff))):
        t.write_csv(a.tables / f"t3_ab1_{a.source}_{nm}.csv", include_bom=True)
    print(json.dumps({"random_ap": float(an.mean()), "n": n, "pos": p, "daily": nd, "sec": round(time.time() - t0)}, ensure_ascii=False))
    for r in summ + diff:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
