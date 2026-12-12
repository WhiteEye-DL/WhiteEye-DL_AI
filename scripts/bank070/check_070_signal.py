"""070 예비 결과 점검 · 양성 대조 · 구조 분석 · 012 점검 (독립 확인용). 9/6(day 5)까지만 쓴다. 평가 9/7~8 은 읽지 않는다.

사용: PYTHONPATH=src python scripts/bank070/check_070_signal.py --out <폴더> --raw <원본 폴더> --processed <공통 가공 폴더> [--part 1 2 3 4]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_bias import ROOT, TRAIN, ap_auc, perm_pos, random_baseline  # noqa: E402
from whiteeye.bank_view import evaluate_bank  # noqa: E402
from whiteeye.data import bank070 as B  # noqa: E402
from whiteeye.data.patterns import parse_patterns  # noqa: E402
from whiteeye.utils import data_path, processed_dir  # noqa: E402

RNG = np.random.default_rng(1212)
P = dict(objective="binary", num_leaves=31, min_child_samples=100, lambda_l2=10, learning_rate=0.05, bagging_fraction=0.8,
         bagging_freq=1, feature_fraction=0.8, verbose=-1, num_threads=6)     # D03 계열 설정(새로 고르지 않음)
R: dict = {}


def load(bank):
    d = ROOT / f"outputs/wk1212_{bank}A"
    G = json.loads((d / "feature_groups.json").read_text("utf-8"))
    F = pl.read_parquet(d / "features.parquet").filter(pl.col("day") <= 5)
    F = F.join(pl.read_parquet(d / "labels.parquet"), on="tx_id", how="left", maintain_order="left") \
        .join(pl.read_parquet(d / "edges.parquet", columns=["tx_id", "src", "dst"]), on="tx_id", how="left", maintain_order="left")
    return F.rename({"is_laundering": "y"}), G


def mat(F, cols):
    return F.select(pl.col(c).cast(pl.Float32) for c in cols).to_numpy()


def fit(Xtr, ytr, cats, seed=42, rounds=100, valid=None, **kw):
    import lightgbm as lgb
    ds = lgb.Dataset(Xtr, ytr, categorical_feature=cats, free_raw_data=False)
    rec, cb, vs = {}, [], None
    if valid is not None:
        vs = [ds, lgb.Dataset(*valid, reference=ds, categorical_feature=cats)]
        cb = [lgb.record_evaluation(rec)] + ([lgb.early_stopping(kw.pop("early"), verbose=False)] if "early" in kw else [])
        kw["metric"] = ["average_precision", "binary_logloss"]; kw.setdefault("first_metric_only", True)
    m = lgb.train({**P, "seed": seed, **kw}, ds, rounds, valid_sets=vs, valid_names=["tr", "va"] if vs else None, callbacks=cb)
    return m, rec


def np_eval(y, s, tx, k=500):
    """evaluate_bank 와 무관하게 직접 짠 평가: 계단식 AP(동점 한 덩어리), 상위 K(동점이면 tx_id 작은 것 먼저)."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    u, inv = np.unique(-s, return_inverse=True)
    tp, n = np.cumsum(np.bincount(inv, y)), np.cumsum(np.bincount(inv))
    rec = tp / y.sum()
    ap = float(np.sum(np.diff(np.r_[0, rec]) * tp / n))
    top = sorted(range(len(y)), key=lambda i: (-s[i], tx[i]))[:k]
    hit = int(y[top].sum())
    return {"ap": ap, "tp": hit, "recall": hit / y.sum(), "precision": hit / min(k, len(y))}


def both_eval(F5, s, bank, name):
    cand = F5.select(pl.col("tx_id").cast(pl.Int64), pl.col("day").cast(pl.Int32), pl.col("y").alias("is_laundering"))
    r = evaluate_bank(cand, cand.select("tx_id", pl.Series("score", s)), bank=bank, scenario="A", model_id=name, run_id="check",
                      eval_days=(5,))[-1]
    me = np_eval(F5["y"].to_numpy(), s, F5["tx_id"].to_list())
    same = abs(r["ap"] - me["ap"]) < 1e-12 and r["n_tp"] == me["tp"] and abs(r["recall_at_k"] - me["recall"]) < 1e-12 \
        and abs(r["precision_at_k"] - me["precision"]) < 1e-12
    return {"ap": r["ap"], "auc": ap_auc(F5["y"].to_numpy(), s)["roc_auc"], "tp500": r["n_tp"], "두 평가 일치": bool(same)}


# ================================================================== 1. 파이프라인 점검
def part1(out, raw):
    o = {}
    F, G = load("070")
    d = ROOT / "outputs/wk1212_070A"
    nodes = pl.read_parquet(d / "nodes.parquet")
    # (1) 원본 행과 무작위 대조 — 줄 번호로 직접 읽음
    ids = set(F.filter(pl.col("y") == 1)["tx_id"].to_list()) | set(RNG.choice(F["tx_id"].to_numpy(), 1000, replace=False).tolist())
    got, cnt = {}, {"rows": 0, "070_bank_strings": set()}
    with open(raw / "HI-Small_Trans.csv", encoding="utf-8") as fh:
        rd = csv.reader(fh); next(rd)
        for i, r in enumerate(rd):
            if i in ids:
                got[i] = r
            for b in (r[1], r[3]):
                if b.lstrip("0") == "70":
                    cnt["070_bank_strings"].add(b)
    nm = dict(zip(nodes["node"].to_list(), zip(nodes["bank"].to_list(), nodes["account"].to_list())))
    bad = 0
    for x in F.filter(pl.col("tx_id").is_in(list(ids))).select("tx_id", "day", "t", "from_bank", "to_bank", "src", "dst", "y").to_dicts():
        r = got[x["tx_id"]]
        hh, mm = r[0][11:].split(":")
        bad += not ((x["from_bank"], x["to_bank"]) == (r[1], r[3]) and nm[x["src"]] == (r[1], r[2]) and nm[x["dst"]] == (r[3], r[4])
                    and x["y"] == int(r[10]) and x["day"] == int(r[0][8:10]) - 1 and x["t"] == x["day"] * 1440 + int(hh) * 60 + int(mm))
    o["원본 줄 번호 대조"] = {"대조한 거래": len(ids), "그중 양성": int(F.filter(pl.col("tx_id").is_in(list(ids)))["y"].sum()), "불일치": bad,
                         "정수 70 이 되는 원본 은행 문자열": sorted(cnt["070_bank_strings"])}
    # (2) 모델 점검
    cols = [c for g in ("basic", "hist", "rel", "mask") for c in G[g]]
    cats = [i for i, c in enumerate(cols) if c in G["categorical"]]
    tr, va = F.filter(pl.col("day").is_in(TRAIN)), F.filter(pl.col("day") == 5)
    Xt, yt, Xv, yv = mat(tr, cols), tr["y"].to_numpy().astype(int), mat(va, cols), va["y"].to_numpy().astype(int)
    base_ll = -(yt.mean() * np.log(yt.mean()) + (1 - yt.mean()) * np.log(1 - yt.mean()))
    o["기저"] = {"학습 양성 비율": yt.mean(), "9/6 양성 비율": yv.mean(), "학습 상수 예측 logloss": base_ll}
    rb = random_baseline([("day 5", len(yv), int(yv.sum()))], 4000).to_dicts()[0]
    o["9/6 무작위 점수"] = rb
    runs, curves = [], []
    spw = (yt == 0).sum() / yt.sum()
    variants = {"기본 · 조기 종료 80(9/6 AP)": dict(rounds=600, early=80), "기본 · 600회 고정": dict(rounds=600),
                "양성 가중 √비율 · 600회": dict(rounds=600, scale_pos_weight=float(np.sqrt(spw))),
                "양성 가중 전체 비율 · 600회": dict(rounds=600, scale_pos_weight=float(spw)),
                "작은 모델(잎 7) · 300회": dict(rounds=300, num_leaves=7)}
    for n, kw in variants.items():
        kw = dict(kw); r = kw.pop("rounds")
        for seed in (42, 43, 44):
            m, rec = fit(Xt, yt, cats, seed, r, (Xv, yv), **kw)
            s, st = m.predict(Xv), m.predict(Xt)
            e, er = both_eval(va, s, "070", n), both_eval(va, -s, "070", n)
            et = ap_auc(yt, st)
            runs.append({"설정": n, "seed": seed, "쓴 반복 수": m.best_iteration or r, "학습 AP": et["average_precision"], "학습 AUC": et["roc_auc"],
                         "학습 logloss": -np.mean(yt * np.log(np.clip(st, 1e-9, 1)) + (1 - yt) * np.log(np.clip(1 - st, 1e-9, 1))),
                         "9/6 AP": e["ap"], "9/6 AUC": e["auc"], "9/6 상위500 양성": e["tp500"], "뒤집은 점수 AP": er["ap"],
                         "뒤집은 점수 상위500 양성": er["tp500"], "평가 두 방식 일치": e["두 평가 일치"] and er["두 평가 일치"],
                         "9/6 점수 고유값 수": len(np.unique(s)), "9/6 점수 p1": np.quantile(s, 0.01), "p50": np.median(s), "p99": np.quantile(s, 0.99),
                         "max": s.max()})
            if seed == 42:
                for who in ("tr", "va"):
                    for met in rec[who]:
                        curves += [{"설정": n, "구간": who, "지표": met, "반복": i + 1, "값": v} for i, v in enumerate(rec[who][met])]
        print(runs[-1], flush=True)
    # (3) 범주형 처리: 코드 순서를 바꿔도(범주로 취급하면 결과가 사실상 같아야 함), 범주 지정을 빼도
    m2, _ = fit(Xt, yt, "auto", 42, 600, (Xv, yv), early=80)
    runs.append({"설정": "범주 지정 없음(숫자로)", "seed": 42, "쓴 반복 수": m2.best_iteration, **{k2: v for k2, v in zip(("9/6 AP", "9/6 AUC", "9/6 상위500 양성"),
                 (lambda e: (e["ap"], e["auc"], e["tp500"]))(both_eval(va, m2.predict(Xv), "070", "x")))}})
    pl.DataFrame(runs, infer_schema_length=None).write_csv(out / "c1_070_model_checks.csv")
    pl.DataFrame(curves).write_csv(out / "c1_070_curves.csv")
    R["1_파이프라인"] = o
    print(json.dumps(o, ensure_ascii=False, default=float), flush=True)


# ================================================================== 2. 양성 대조(인위 신호)
def part2(out):
    F, G = load("070")
    F = F.filter(pl.col("day") >= 1)
    cols = [c for g in ("basic", "hist", "rel", "mask") for c in G[g]]
    cats = [i for i, c in enumerate(cols) if c in G["categorical"]]
    X, day, y = mat(F, cols), F["day"].to_numpy(), F["y"].to_numpy().astype(int)
    tr, va = day <= 4, day == 5

    def z(c):
        v = F[c].cast(pl.Float64).fill_null(-1).to_numpy(); r = np.empty(len(v))
        for d in np.unique(day):
            r[day == d] = (stats.rankdata(v[day == d]) - 0.5) / (day == d).sum()
        return stats.norm.ppf(r)
    sig = {"금액(거래 특성)": z("log_amt_paid_usd"), "받는 계좌의 과거 건수(이력)": z("dst_in_cnt"),
           "금액×직전 거래 간격(상호작용)": (z("log_amt_paid_usd") * z("pair_dt_last"))}
    sd5 = None
    rows = []
    for name, v in sig.items():
        v = (v - v.mean()) / v.std()
        for beta in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
            if beta == 0 and name != "금액(거래 특성)":
                continue
            for rep in range(8 if beta == 0 else 4):
                yy = np.zeros(len(y), int); w = np.exp(np.clip(beta * v, -12, 12))
                for d in np.unique(day):
                    i = np.flatnonzero(day == d)
                    yy[RNG.choice(i, y[i].sum(), replace=False, p=w[i] / w[i].sum())] = 1
                m, _ = fit(X[tr], yy[tr], cats, 42 + rep, 100)
                e, orc = ap_auc(yy[va], m.predict(X[va])), ap_auc(yy[va], v[va])
                top = v[va] >= np.quantile(v[va], 0.9)
                rows.append({"신호": name if beta else "없음(무작위)", "세기 β": beta, "반복": rep, "정답 신호 AUC": orc["roc_auc"],
                             "상위 10% 위험배수": float(w[va][top].mean() / w[va].mean()), "모델 AUC(9/6)": e["roc_auc"], "모델 AP(9/6)": e["average_precision"]})
        print(name, flush=True)
    n1 = int(y[va].sum())
    sd5 = np.sqrt(1 / (12 * n1))
    t = pl.DataFrame(rows)
    t.write_csv(out / "c2_planted_signal_raw.csv")
    g = t.group_by("신호", "세기 β").agg(pl.col("정답 신호 AUC").mean(), pl.col("상위 10% 위험배수").mean(), pl.col("모델 AUC(9/6)").mean().alias("모델 AUC 평균"),
                                      pl.col("모델 AUC(9/6)").min().alias("모델 AUC 최소"), pl.col("모델 AP(9/6)").mean().alias("모델 AP 평균"),
                                      (pl.col("모델 AUC(9/6)") > 0.5 + 1.645 * sd5).mean().alias("단측 5% 기준으로 잡은 비율")).sort("신호", "세기 β")
    g.write_csv(out / "c2_planted_signal.csv")
    R["2_양성대조"] = {"9/6 양성 수": n1, "무작위 AUC 표준편차(이론)": float(sd5), "표": g.to_dicts()}
    print(g, flush=True)


# ================================================================== 3. 구조
def within_rank(F, cols):
    day = F["day"].to_numpy(); Z = np.empty((F.height, len(cols)), np.float32)
    for j, c in enumerate(cols):
        v = F[c].cast(pl.Float64).fill_null(-1).to_numpy()
        for d in np.unique(day):
            i = day == d
            Z[i, j] = (stats.rankdata(v[i], "average") - 0.5) / i.sum()
    return Z


def ks_table(F, y, cols, n_perm):
    """날짜 안 순위로 바꾼 뒤 양성 vs 전체의 KS. 동점이 많은 열도 순열 분포로 p 를 구해 문제가 없다. 보정 = BH."""
    Z = within_rank(F, cols); day = F["day"].to_numpy(); draws = perm_pos(day, y, n_perm); rows = []
    for j, c in enumerate(cols):
        u, inv = np.unique(Z[:, j], return_inverse=True)
        cdf = np.cumsum(np.bincount(inv)) / len(inv)
        ks = lambda r: np.abs(np.cumsum(np.bincount(inv[r], minlength=len(u))) / len(r) - cdf).max()  # noqa: E731
        obs = ks(np.flatnonzero(y == 1)); null = np.array([ks(r) for r in draws])
        x = F[c].cast(pl.Float64)
        rows.append({"feature": c, "ks": obs, "p": (1 + (null >= obs).sum()) / (1 + n_perm), "양성 중앙값": x.filter(pl.Series(y == 1)).median(),
                     "음성 중앙값": x.filter(pl.Series(y == 0)).median(), "양성 null 비율": x.filter(pl.Series(y == 1)).is_null().mean(),
                     "음성 null 비율": x.filter(pl.Series(y == 0)).is_null().mean()})
    t = pl.DataFrame(rows).sort("p")
    q = t["p"].to_numpy() * t.height / np.arange(1, t.height + 1)
    return t.with_columns(pl.Series("p_BH", np.minimum(1, np.minimum.accumulate(q[::-1])[::-1])))


def lodo_scores(X, y, day, cats, seeds=(42, 43, 44)):
    p = np.zeros(len(y))
    for d in np.unique(day):
        for s in seeds:
            p[day == d] += fit(X[day != d], y[day != d], cats, s, 100)[0].predict(X[day == d]) / len(seeds)
    return p


def day_mean(y, p, day):
    r = [(ap_auc(y[day == d], p[day == d]), y[day == d].sum(), y[day == d].mean()) for d in np.unique(day)]
    w = np.array([x[1] for x in r], float)
    return {"auc": float(sum(x[0]["roc_auc"] * x[1] for x in r) / w.sum()), "ap": float(sum(x[0]["average_precision"] * x[1] for x in r) / w.sum()),
            "기저율 대비 ap": float(sum(x[0]["average_precision"] / x[2] * x[1] for x in r) / w.sum()), "양성": int(w.sum())}


def feature_sets(F, G, bank, seeds=(42, 43, 44)):
    rows = []
    y, day = F["y"].to_numpy().astype(int), F["day"].to_numpy()
    sets = {"거래 특성": G["basic"], "거래+이력": G["basic"] + G["hist"], "거래+관계": G["basic"] + G["rel"],
            "거래+이력+관계": G["basic"] + G["hist"] + G["rel"] + G["mask"]}
    S = {}
    for n, cols in sets.items():
        S[n] = lodo_scores(mat(F, cols), y, day, [i for i, c in enumerate(cols) if c in G["categorical"]], seeds)
        rows.append({"은행": bank, "특성": n, "열 수": len(cols), **day_mean(y, S[n], day)})
        print(rows[-1], flush=True)
    return rows, S


def part3(out, raw, proc):
    o = {}
    F, G = load("070")
    tr = F.filter(pl.col("day").is_in(TRAIN)); y = tr["y"].to_numpy().astype(int)
    cols = [c for g in ("basic", "hist", "rel") for c in G[g] if c not in G["constant_on_fit_days"]]
    k = ks_table(tr, y, cols, 2000); k.write_csv(out / "c3_ks_pos_vs_neg_train.csv")
    o["KS"] = {"열": k.height, "p<0.05": int((k["p"] < 0.05).sum()), "우연 기대": 0.05 * k.height, "BH 보정 후 최소": float(k["p_BH"].min()),
               "상위": k.head(5).select("feature", "ks", "p", "p_BH").to_dicts()}
    print(o["KS"], flush=True)
    # 학습 → 9/6 분포 변화(라벨과 무관)
    va = F.filter(pl.col("day") == 5); rows = []
    for c in cols:
        a, b = tr[c].cast(pl.Float64), va[c].cast(pl.Float64)
        rows.append({"feature": c, "ks_학습_vs_9/6": float(stats.ks_2samp(a.drop_nulls().to_numpy(), b.drop_nulls().to_numpy()).statistic),
                     "학습 중앙값": a.median(), "9/6 중앙값": b.median(), "학습 null": a.is_null().mean(), "9/6 null": b.is_null().mean(),
                     "9/6 이 학습 최댓값 초과 비율": float((b > a.max()).mean() or 0)})
    s = pl.DataFrame(rows).sort("ks_학습_vs_9/6", descending=True); s.write_csv(out / "c3_shift_train_vs_0906.csv")
    o["분포 변화"] = {"KS>0.3 열": s.filter(pl.col("ks_학습_vs_9/6") > 0.3)["feature"].to_list(),
                  "9/6 값 절반 이상이 학습 최댓값 밖": s.filter(pl.col("9/6 이 학습 최댓값 초과 비율") > 0.5)["feature"].to_list()}
    # 특성 묶음별 추가 효과(day 1~5, 하루씩 빼고 예측)
    f15 = F.filter(pl.col("day") >= 1)
    rows, _ = feature_sets(f15, G, "070", (42,))
    pl.DataFrame(rows).write_csv(out / "c3_feature_sets_070.csv"); o["특성 묶음"] = rows
    # 원본 패턴 파일과 대조
    att, pr = parse_patterns(raw / "HI-Small_Patterns.txt")
    inv = pr.filter((pl.col("from_bank") == "070") | (pl.col("to_bank") == "070"))
    own = set(pl.read_parquet(ROOT / "outputs/wk1212_070A/nodes.parquet").filter(pl.col("is_own") == 1)["account"])
    i12 = pr.filter((pl.col("from_bank") == "012") | (pl.col("to_bank") == "012"))
    o["패턴 파일"] = {"블록": att.height, "거래": pr.height, "070 관여": inv.height, "070 자기 계좌번호가 나온 행": pr.filter(
        pl.col("from_account").is_in(list(own)) | pl.col("to_account").is_in(list(own))).height, "012 관여": i12.height,
        "지급 방식": pr["payment_format"].value_counts().to_dicts()}
    print(o["패턴 파일"], flush=True)
    # 관계 신호: 수취 계좌 · 2-hop 이웃이 다른 양성과 연결된 정도(라벨 기반 · 전체 시야 · 설명용)
    b = pl.scan_parquet(proc / "base.parquet").filter(pl.col("day") <= 4).select("tx_id", "src", "dst", "day", "is_laundering", "from_bank_id",
                                                                                   "to_bank_id").collect(engine="streaming")
    n = int(max(b["src"].max(), b["dst"].max())) + 1
    ob = b.filter((pl.col("from_bank_id") != 70) & (pl.col("to_bank_id") != 70) & (pl.col("src") != pl.col("dst")))
    me = b.filter((pl.col("from_bank_id") == 70) & (pl.col("day") >= 1)).sort("tx_id")
    yy, dd, dst = me["is_laundering"].to_numpy(), me["day"].to_numpy(), me["dst"].to_numpy()
    feats = {}

    def links(e):
        s_, d_ = e["src"].to_numpy(), e["dst"].to_numpy(); l_ = e["is_laundering"].to_numpy() == 1
        bad = np.zeros(n, np.float32); bad[s_[l_]] = 1; bad[d_[l_]] = 1
        A = sparse.csr_matrix((np.ones(len(s_), np.float32), (s_, d_)), shape=(n, n)); A = ((A + A.T) > 0).astype(np.float32)
        h2 = A @ bad
        return bad, (h2 > 0).astype(np.float32), ((A @ h2) > 0).astype(np.float32), (np.asarray(A.sum(1)).ravel())
    allv = links(ob)
    names = ("수취 계좌가 다른 은행 양성 거래에 나옴", "그 계좌의 이웃이 양성 거래에 나옴(1-hop)", "이웃의 이웃이 양성 거래에 나옴(2-hop)", "다른 은행 거래 상대 수")
    for nm, v in zip(names, allv):
        feats[nm + " · day 0~4 전체(미래 포함, 설명용)"] = v[dst]
    pv = [np.zeros(len(dst), np.float32) for _ in names]
    for d in TRAIN:
        for j, v in enumerate(links(ob.filter(pl.col("day") < d))):
            pv[j][dd == d] = v[dst[dd == d]]
    for nm, v in zip(names, pv):
        feats[nm + " · 전날까지"] = v
    m70 = me.select(pl.Series("y", yy), "day", "dst")
    prev = np.zeros(len(dst), np.float32)                     # 070 이 보낸 양성을 전날까지 받은 적 있는가
    z0 = b.filter((pl.col("from_bank_id") == 70) & (pl.col("is_laundering") == 1))
    for d in TRAIN:
        s0 = np.zeros(n, np.float32); s0[z0.filter(pl.col("day") < d)["dst"].to_numpy()] = 1
        prev[dd == d] = s0[dst[dd == d]]
    feats["수취 계좌가 전날까지 070 양성을 받은 적 있음"] = prev
    dr = perm_pos(dd, yy, 5000); rows = []
    for nm, v in feats.items():
        ob_, nu = v[yy == 1].mean(), v[dr].mean(1)
        lo, hi = (nu <= ob_).mean(), (nu >= ob_).mean()
        rows.append({"관계": nm, "양성 평균": float(ob_), "같은 수 무작위 거래 평균": float(nu.mean()), "무작위 95% 하한": float(np.quantile(nu, .025)),
                     "무작위 95% 상한": float(np.quantile(nu, .975)), "p(양측)": float(min(1, 2 * min(lo, hi)))})
    t = pl.DataFrame(rows); t.write_csv(out / "c3_relation_signal.csv"); o["관계 신호"] = rows
    print(t, m70.height, flush=True)
    R["3_구조"] = o


# ================================================================== 4. 012
def part4(out):
    o = {}
    F, G = load("012")
    f = F.filter(pl.col("day") >= 1); y, day = f["y"].to_numpy().astype(int), f["day"].to_numpy()
    rows, S = feature_sets(f, G, "012")
    full = S["거래+이력+관계"]
    ach_code = G["category_vocab"]["payment_format"].index("ACH")
    ach = (f["payment_format_code"] == ach_code).to_numpy()
    first = (f["pair_cnt"] == 0).to_numpy()
    simple = {"지급 방식만(ACH=1)": ach.astype(float), "이 쌍의 과거 거래 없음": first.astype(float), "ACH 이면서 과거 거래 없는 쌍": (ach & first).astype(float),
              "쌍 과거 건수 적을수록": -f["pair_cnt"].fill_null(0).to_numpy(), "송신 계좌 과거 건수 많을수록": f["src_out_cnt"].fill_null(0).to_numpy().astype(float),
              "수취 계좌 과거 건수 많을수록": f["dst_in_cnt"].fill_null(0).to_numpy().astype(float), "금액 클수록": f["log_amt_paid_usd"].to_numpy().astype(float)}
    for n, s in simple.items():
        rows.append({"은행": "012", "특성": "단순: " + n, "열 수": 1, **day_mean(y, np.asarray(s, float), day)})
    cat1 = ["payment_format_code"]
    rows.append({"은행": "012", "특성": "LightGBM 지급 방식 열만", "열 수": 1, **day_mean(y, lodo_scores(mat(f, cat1), y, day, [0]), day)})
    pl.DataFrame(rows).write_csv(out / "c4_012_baselines.csv"); o["비교표"] = rows
    # 부분집합: 같은 점수를 ACH 안에서만, 학습에서 본 계좌를 빼고
    sub = []
    src, dst = f["src"].to_numpy(), f["dst"].to_numpy()

    def add(nm, mask, s):
        ds = [d for d in np.unique(day) if y[mask & (day == d)].sum() > 0]
        m = mask & np.isin(day, ds)
        sub.append({"대상": nm, "거래": int(m.sum()), **day_mean(y[m], s[m], day[m]), "기저율": float(y[m].mean())})
    posacc = {d: set(np.r_[src[(day != d) & (y == 1)], dst[(day != d) & (y == 1)]].tolist()) for d in np.unique(day)}
    hit_s = np.array([(a in posacc[d]) for a, d in zip(src, day)]); hit_d = np.array([(a in posacc[d]) for a, d in zip(dst, day)])
    own_pos = y == 1
    for nm, s in (("전체 특성", full), ("거래 특성", S["거래 특성"])):
        add(f"{nm} · 모든 거래", np.ones(len(y), bool), s); add(f"{nm} · ACH 만", ach, s)
        add(f"{nm} · ACH + 과거 없는 쌍만", ach & first, s)
        add(f"{nm} · 다른 날 양성이던 계좌 제외", ~hit_s & ~hit_d, s); add(f"{nm} · ACH, 다른 날 양성이던 계좌 제외", ach & ~hit_s & ~hit_d, s)
    cols = G["basic"] + G["hist"] + G["rel"] + G["mask"]
    cats = [i for i, c in enumerate(cols) if c in G["categorical"]]
    sa = np.zeros(len(y)); sa[ach] = lodo_scores(mat(f.filter(pl.Series(ach)), cols), y[ach], day[ach], cats)
    add("ACH 만으로 학습 · ACH 만 평가", ach, sa)
    add("ACH 만으로 학습 · ACH + 과거 없는 쌍만", ach & first, sa)
    pl.DataFrame(sub).write_csv(out / "c4_012_subsets.csv"); o["부분집합"] = sub
    print(pl.DataFrame(sub), flush=True)
    o["양성 계좌 재등장"] = {"양성": int(own_pos.sum()), "송신이 다른 날에도 양성": int((hit_s & own_pos).sum()), "수취가 다른 날에도 양성": int((hit_d & own_pos).sum()),
                        "양성의 고유 송신 계좌": len(set(src[own_pos].tolist())), "고유 수취 계좌": len(set(dst[own_pos].tolist())),
                        "양성 중 ACH": int((ach & own_pos).sum()), "ACH 양성 중 과거 없는 쌍": int((ach & first & own_pos).sum())}
    # 9/6 하루: 9/2~5 로 학습, 양성 20건의 불확실성(부트스트랩) · 시드 변동
    tr, va = day <= 4, day == 5
    X = mat(f, cols); aps = []
    for s in range(42, 52):
        aps.append(ap_auc(y[va], fit(X[tr], y[tr], cats, s, 100)[0].predict(X[va])))
    p = fit(X[tr], y[tr], cats, 42, 100)[0].predict(X[va]); yv = y[va]; ip, ineg = np.flatnonzero(yv == 1), np.flatnonzero(yv == 0)
    bs = [ap_auc(*(lambda i: (yv[i], p[i]))(np.r_[RNG.choice(ip, len(ip)), RNG.choice(ineg, len(ineg))]))["average_precision"] for _ in range(500)]
    e = both_eval(f.filter(pl.Series(va)), p, "012", "012")
    o["9/6(9/2~5 학습, 100회)"] = {**e, "시드 10개 AP 범위": [min(a["average_precision"] for a in aps), max(a["average_precision"] for a in aps)],
                                "부트스트랩 AP 95%": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], "양성": int(yv.sum())}
    m = fit(X[tr], y[tr], cats, 42, 100)[0]
    g = sorted(zip(m.feature_importance("gain"), cols), reverse=True)[:12]; tot = m.feature_importance("gain").sum()
    o["중요도(gain 비중)"] = [{"열": c, "비중": float(v / tot)} for v, c in g]
    k = ks_table(f.filter(pl.col("day") <= 4), y[tr], [c for c in G["basic"] + G["hist"] + G["rel"] if f[c].n_unique() > 1], 500)
    k.write_csv(out / "c4_012_ks.csv")
    o["KS"] = {"BH<0.05 열": int((k["p_BH"] < 0.05).sum()), "열": k.height}
    R["4_012"] = o
    print(json.dumps({a: b for a, b in o.items() if a not in ("비교표", "부분집합")}, ensure_ascii=False, default=float), flush=True)


# ================================================================== 5. 거래 특성만 쓴 모델의 약한 신호 재확인
def part5(out, n_perm=40):
    """3부에서 '거래 특성'만 AUC 0.546 이 나와, 순열 · 앞 방향 예측 · 쓰지 않은 날(9/1)로 다시 확인한다. 9/7~8 은 보지 않는다."""
    F, G = load("070")
    cols = [c for c in G["basic"] if c not in G["constant_on_fit_days"]]
    cats = [i for i, c in enumerate(cols) if c in G["categorical"]]
    X, y, day = mat(F, cols), F["y"].to_numpy().astype(int), F["day"].to_numpy()
    m = day >= 1
    o, rows = {}, []
    p = lodo_scores(X[m], y[m], day[m], cats, (42,)); ob = day_mean(y[m], p, day[m])
    o["하루씩 빼기(day 1~5)"] = {**ob, "날짜별 AUC": {int(d): ap_auc(y[m][day[m] == d], p[day[m] == d])["roc_auc"] for d in range(1, 6)}}
    print(o, flush=True)
    for name, tr, te in (("9/2~5 학습 → 9/6", (day >= 1) & (day <= 4), day == 5), ("9/2~6 학습 → 9/1(한 번도 안 쓴 날)", m, day == 0)):
        for s in range(42, 47):
            r = ap_auc(y[te], fit(X[tr], y[tr], cats, s, 100)[0].predict(X[te]))
            rows.append({"시험": name, "seed": s, "양성": int(y[te].sum()), "기저율": float(y[te].mean()), **r})
        a = np.mean([r["roc_auc"] for r in rows if r["시험"] == name]); sd = np.sqrt(1 / 12 / y[te].sum())
        o[name] = {"AUC 평균(시드 5개)": float(a), "무작위 표준편차": float(sd), "p(단측)": float(stats.norm.sf((a - .5) / sd)),
                   "AP 평균": float(np.mean([r["average_precision"] for r in rows if r["시험"] == name])), "기저율": float(y[te].mean())}
        print(name, o[name], flush=True)
    pl.DataFrame(rows).write_csv(out / "c5_070_basic_forward.csv")
    null = []
    for r in perm_pos(day[m], y[m], n_perm):
        yy = np.zeros(m.sum(), int); yy[r] = 1
        null.append(day_mean(yy, lodo_scores(X[m], yy, day[m], cats, (42,)), day[m])["auc"])
        if len(null) % 10 == 0:
            print(len(null), np.mean(null), np.std(null), flush=True)
    null = np.array(null)
    o["순열"] = {"횟수": n_perm, "평균": float(null.mean()), "표준편차": float(null.std(ddof=1)), "최대": float(null.max()),
               "p(단측)": float((1 + (null >= ob["auc"]).sum()) / (1 + n_perm)), "정규근사 p": float(stats.norm.sf((ob["auc"] - null.mean()) / null.std(ddof=1)))}
    R["5_거래특성_재확인"] = o
    print(o["순열"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--processed", type=Path)
    ap.add_argument("--part", type=int, nargs="*", default=[1, 2, 3, 4])
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.out.mkdir(parents=True, exist_ok=True)
    raw, proc = a.raw or data_path("raw"), a.processed or processed_dir()
    for p in a.part:
        {1: lambda: part1(a.out, raw), 2: lambda: part2(a.out), 3: lambda: part3(a.out, raw, proc), 4: lambda: part4(a.out),
         5: lambda: part5(a.out)}[p]()
        fp = a.out / "check_summary.json"
        old = json.loads(fp.read_text("utf-8")) if fp.exists() else {}
        fp.write_text(json.dumps({**old, **R}, ensure_ascii=False, indent=1, default=float), "utf-8")
    print("끝", flush=True)


if __name__ == "__main__":
    main()
