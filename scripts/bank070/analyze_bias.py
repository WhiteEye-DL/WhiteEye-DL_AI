"""070 A 편향 · 지름길 분석(2단계). 학습 day 1~4 가 중심이고 day 5~7 은 분포 설명에만 쓴다(설정 선택에 쓰지 않음).

사용: PYTHONPATH=src python scripts/bank070/analyze_bias.py --out <결과 폴더> --processed <HI-Small 공통 가공 폴더> [--raw <원본 폴더>]
각 검정의 귀무가설은 '양성이 같은 날 거래들 사이에 무작위로 놓였다'이고, 날짜 안에서 라벨을 섞어 p 값을 구한다.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.data import bank070 as B  # noqa: E402
from whiteeye.evaluate import ap_auc  # noqa: E402
from whiteeye.utils import data_path, processed_dir  # noqa: E402

RNG = np.random.default_rng(20261212)
TRAIN = [1, 2, 3, 4]
KEY = ["from_bank", "from_account", "to_bank", "to_account", "payment_format", "payment_currency", "receiving_currency",
       "amount_paid"]
S: dict = {}


def cp(k, n, a=0.05):
    """Clopper-Pearson 95% 구간."""
    return (0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1), 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k))


def perm_pos(day, y, n):
    """날짜별 양성 수를 유지하며 양성 위치를 n 번 새로 뽑는다 → (n, 양성 수) 행 번호."""
    out = []
    for d in np.unique(day):
        idx, k = np.flatnonzero(day == d), int(y[day == d].sum())
        out.append(np.stack([RNG.choice(idx, k, replace=False) for _ in range(n)]))
    return np.concatenate(out, 1)


# ------------------------------------------------------------------ 1. 매일 같은 거래가 반복되는가
def recurrence(tx, bank, out):
    act = {d[0]: set(g.select(KEY).rows()) for d, g in tx.group_by("day")}
    pos = {d[0]: set(g.filter(pl.col("is_laundering") == 1).select(KEY).rows()) for d, g in tx.group_by("day")}
    dup = tx.height - sum(len(v) for v in act.values())
    rows = []
    for a, b in combinations(sorted(act), 2):
        c = act[a] & act[b]
        pa, pb = len(pos[a] & c), len(pos[b] & c)
        rows.append({"day_a": a, "day_b": b, "n_a": len(act[a]), "n_b": len(act[b]), "common": len(c), "pos_a_in_common": pa,
                     "pos_b_in_common": pb, "both_pos": len(pos[a] & pos[b]), "expected_both": pa * pb / len(c) if c else None})
    r = pl.DataFrame(rows)
    r.write_csv(out / f"t1_recurrence_{bank}.csv")

    def summ(x):
        o, e = int(x["both_pos"].sum()), float(x["expected_both"].fill_null(0).sum())
        return {"쌍": x.height, "두 날 모두 양성": o, "무작위 기대": round(e, 3), "p(이만큼 이상)": float(stats.poisson.sf(o - 1, e))}
    n_days = tx.group_by(KEY).agg(pl.col("day").n_unique().alias("nd"))
    t = tx.join(n_days, on=KEY, how="left").filter(pl.col("day").is_between(1, 7))
    S[f"recurrence_{bank}"] = {
        "같은 날 안에서 키가 겹치는 거래": dup,
        "day 1~4 쌍": summ(r.filter(pl.col("day_a").is_in(TRAIN) & pl.col("day_b").is_in(TRAIN))), "day 0~7 쌍": summ(r),
        "다른 날에도 똑같이 있는 거래 비율(음성)": float((t.filter(pl.col("is_laundering") == 0)["nd"] > 1).mean()),
        "다른 날에도 똑같이 있는 거래 비율(양성)": float((t.filter(pl.col("is_laundering") == 1)["nd"] > 1).mean())}
    return r


# ------------------------------------------------------------------ 2. 조건별 양성 비율과 무작위 배정 검정
def rate_table(df, col, name):
    g = df.group_by(col).agg(pl.len().alias("n"), pl.col("y").sum().alias("pos")).sort(col)
    ci = [cp(int(k), int(n)) for n, k in g.select("n", "pos").rows()]
    return g.select(pl.lit(name).alias("factor"), pl.col(col).cast(pl.String).alias("level"), "n", "pos",
                    (pl.col("pos") / pl.col("n") * 1e4).alias("rate_per_10k"),
                    pl.Series("lo_per_10k", [c[0] * 1e4 for c in ci]), pl.Series("hi_per_10k", [c[1] * 1e4 for c in ci]),
                    (pl.col("n") / g["n"].sum()).alias("share_tx"), (pl.col("pos") / max(1, g["pos"].sum())).alias("share_pos"))


def chi_test(df, factors, draws, n_perm):
    """날짜를 층으로 둔 카이제곱: 기대 = Σ_day 양성수_d × (범주 비율 | day d). 분포는 라벨 섞기로 구한다."""
    day, y = df["day"].to_numpy(), df["y"].to_numpy()
    rows = []
    for f in factors:
        code = df[f].cast(pl.String).cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
        code = np.unique(code, return_inverse=True)[1]
        m = code.max() + 1
        e = sum(y[day == d].sum() * np.bincount(code[day == d], minlength=m) / (day == d).sum() for d in np.unique(day))
        x = lambda c: ((np.bincount(c, minlength=m) - e) ** 2 / np.maximum(e, 1e-12)).sum()  # noqa: E731
        obs = x(code[y == 1])
        null = np.array([x(code[r]) for r in draws])
        rows.append({"factor": f, "levels": int(m), "chi2": float(obs), "null_mean": float(null.mean()),
                     "p_perm": float((1 + (null >= obs).sum()) / (1 + n_perm))})
    return pl.DataFrame(rows)


def feature_auc(F, y, cols, draws, n_perm):
    """특성 하나씩의 AUC(날짜 안 순위). 열이 많으므로 최대통계량 순열로 다중 비교를 보정한다."""
    day = F["day"].to_numpy()
    Z = np.empty((F.height, len(cols)), np.float32)
    for j, c in enumerate(cols):
        x = F[c].cast(pl.Float64).fill_null(-1.0).to_numpy()
        for d in np.unique(day):
            i = day == d
            Z[i, j] = (stats.rankdata(x[i]) - 0.5) / i.sum()
    obs = Z[y == 1].mean(0)
    null = np.stack([Z[r].mean(0) for r in draws])
    sd = null.std(0)
    ok = sd > 1e-9
    z, zn = np.zeros(len(cols)), np.zeros_like(null)
    z[ok], zn[:, ok] = (obs[ok] - 0.5) / sd[ok], (null[:, ok] - 0.5) / sd[ok]
    mx = np.abs(zn).max(1)
    return pl.DataFrame({"feature": cols, "auc_within_day": obs, "null_sd": sd, "z": z,
                         "p_raw": [(1 + (np.abs(zn[:, j]) >= abs(z[j])).sum()) / (1 + n_perm) for j in range(len(cols))],
                         "p_adj_max": [(1 + (mx >= abs(v)).sum()) / (1 + n_perm) for v in z]}).sort("p_raw")


# ------------------------------------------------------------------ 3. 모델로 본 신호(하루씩 빼고 학습, day 1~4 안에서만)
def lodo(X, y, day, cats, seed=42, n_round=100):
    import lightgbm as lgb
    p = np.zeros(len(y))
    for d in np.unique(day):
        tr, te = day != d, day == d
        ds = lgb.Dataset(X[tr], y[tr], categorical_feature=cats, free_raw_data=True)
        m = lgb.train({"objective": "binary", "num_leaves": 31, "min_child_samples": 100, "lambda_l2": 10, "learning_rate": 0.05,
                       "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8, "verbose": -1, "seed": seed,
                       "num_threads": 6}, ds, n_round)
        p[te] = m.predict(X[te])
    r = [ap_auc(y[day == d], p[day == d]) for d in np.unique(day)]
    w = np.array([y[day == d].sum() for d in np.unique(day)], float)
    base = np.array([y[day == d].mean() for d in np.unique(day)])
    ap = np.array([x["average_precision"] for x in r]); auc = np.array([x["roc_auc"] for x in r])
    return float((auc * w).sum() / w.sum()), float((ap * w).sum() / w.sum()), float((ap / base * w).sum() / w.sum())


def lodo_test(F, y, cols, catcols, name, n_perm):
    day = F["day"].to_numpy()
    X = F.select(pl.col(c).cast(pl.Float32) for c in cols).to_numpy()
    cats = [i for i, c in enumerate(cols) if c in catcols]
    obs = np.mean([lodo(X, y, day, cats, s) for s in ((42, 43, 44) if n_perm else (42,))], 0)
    null = []
    if n_perm == 0:      # 순열 생략: AUC 표준편차 이론값 √(1/12·양성 수)로 근사(특성별 순열에서 얻은 값과 같음)
        sd = float(np.sqrt(1 / (12 * y.sum())))
        o = {"data": name, "features": len(cols), "n": len(y), "pos": int(y.sum()), "auc": float(obs[0]), "ap": float(obs[1]),
             "ap_over_base": float(obs[2]), "null_auc_mean": 0.5, "null_auc_sd": sd, "n_perm": 0,
             "p_auc": float(stats.norm.sf((obs[0] - 0.5) / sd))}
        print(name, o, flush=True)
        return o
    for r in perm_pos(day, y, n_perm):
        yy = np.zeros_like(y); yy[r] = 1
        null.append(lodo(X, yy, day, cats))
    null = np.array(null)
    o = {"data": name, "features": len(cols), "n": len(y), "pos": int(y.sum()), "auc": obs[0], "ap": obs[1], "ap_over_base": obs[2],
         "null_auc_mean": null[:, 0].mean(), "null_auc_sd": null[:, 0].std(ddof=1), "null_ap_mean": null[:, 1].mean(),
         "null_ap_max": null[:, 1].max(), "n_perm": n_perm, "p_auc": (1 + (null[:, 0] >= obs[0]).sum()) / (1 + n_perm),
         "p_ap": (1 + (null[:, 1] >= obs[1]).sum()) / (1 + n_perm)}
    print(name, {k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in o.items() if k != "data"}, flush=True)
    return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in o.items()}


def random_baseline(days, n_sim=2000):
    """점수가 무작위일 때 일별 AP 와 상위 500 안 양성 수. 건수만 쓴다(모델 결과를 보지 않음)."""
    rows = []
    for name, n, k in days:
        ap = []
        for _ in range(n_sim):
            r = np.sort(RNG.choice(n, k, replace=False) + 1)
            ap.append((np.arange(1, k + 1) / r).mean())
        h = stats.hypergeom(n, k, 500)
        rows.append({"day": name, "n": n, "pos": k, "base_rate": k / n, "random_ap_mean": np.mean(ap),
                     "random_ap_p95": np.quantile(ap, 0.95), "random_ap_p99": np.quantile(ap, 0.99), "tp500_mean": h.mean(),
                     "tp500_p95": h.ppf(0.95), "p_tp500_ge1": h.sf(0), "p_tp500_ge3": h.sf(2)})
    return pl.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--processed", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--perm", type=int, default=10000)
    ap.add_argument("--model-perm", type=int, default=0, help="모델 신호 순열 수(0 이면 이론 근사, 40 은 1GHz 에서 1시간 이상)")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.out.mkdir(parents=True, exist_ok=True)
    raw, proc = (a.raw or data_path("raw")) / "HI-Small_Trans.csv", a.processed or processed_dir()

    T = {}
    for b in ("070", "012"):
        T[b] = B.load_bank_raw(raw, b)
        recurrence(T[b], b, a.out)
        print(b, json.dumps(S[f"recurrence_{b}"], ensure_ascii=False), flush=True)

    # ---- 070 학습 구간 표
    D = ROOT / "outputs/wk1212_070A"
    F = pl.read_parquet(D / "features.parquet")
    G = json.loads((D / "feature_groups.json").read_text("utf-8"))
    L = pl.read_parquet(D / "labels.parquet")
    E = pl.read_parquet(D / "edges.parquet", columns=["tx_id", "src", "dst"])
    allf = F.join(L, on="tx_id", maintain_order="left").join(E, on="tx_id", maintain_order="left").rename({"is_laundering": "y"})
    allf = allf.hstack(T["070"].select("from_account", "to_account", "payment_format", "payment_currency"))
    # 법인 유형 · 은행 국가는 타행 고객 정보라 070 특성이 아니다. 전체 시야 신호 확인용으로만 붙인다
    nd = pl.read_parquet(proc / "nodes.parquet", columns=["key", "bank_country", "entity_type"])
    allf = allf.with_columns(pl.concat_str([pl.col("to_bank").cast(pl.Int64).cast(pl.String), pl.lit(":"), "to_account"]).alias("key")) \
        .join(nd, on="key", how="left", maintain_order="left")
    ord_ = allf.with_columns(((pl.col("tx_id").rank("ordinal").over("day") - 1) * 10 // pl.len().over("day")).alias("file_pos_decile"))
    allf = ord_.with_columns(
        pl.col("log_amt_paid_usd").qcut(10, labels=[f"{i:02d}" for i in range(1, 11)]).cast(pl.String).alias("amount_decile"),
        (pl.col("t") % 60 // 10).alias("minute10"), (pl.col("t") % 1440 // 60).alias("hour_"),
        pl.when(pl.col("direction_wrt_bank") == 1).then(pl.lit("보냄")).otherwise(pl.lit("받음")).alias("direction"),
        pl.when(pl.col("dst_in_cnt").is_null()).then(pl.lit("처음 봄")).when(pl.col("dst_in_cnt") < 3).then(pl.lit("1~2회"))
        .when(pl.col("dst_in_cnt") < 10).then(pl.lit("3~9회")).otherwise(pl.lit("10회 이상")).alias("dst_seen_bin"))
    tr = allf.filter(pl.col("day").is_in(TRAIN))
    y, day = tr["y"].to_numpy().astype(np.int64), tr["day"].to_numpy()

    rt = pl.concat([rate_table(tr, c, n) for c, n in (
        ("direction", "방향"), ("payment_format", "지급 방식"), ("payment_currency", "통화(=자기 계좌)"), ("amount_decile", "금액 10분위(USD)"),
        ("hour_", "시간대"), ("day", "날짜"), ("dst_seen_bin", "받는 계좌를 070이 본 횟수"), ("entity_type", "받는 계좌 법인 유형(070은 못 봄)"))])
    rt.write_csv(a.out / "t2_rates_train.csv")
    acc = rate_table(tr.filter(pl.col("direction_wrt_bank") == 1), "from_account", "자기 계좌").join(
        tr.group_by("from_account").agg(pl.col("payment_currency").first()), left_on="level", right_on="from_account")
    out17 = allf.filter((pl.col("direction_wrt_bank") == 1) & (pl.col("day") >= 1)).group_by("from_account").agg(
        pl.len().alias("n_day1_7"), pl.col("y").sum().alias("pos_day1_7"))
    acc = acc.join(out17, left_on="level", right_on="from_account").sort("n", descending=True)
    acc.write_csv(a.out / "t3_own_accounts.csv")
    S["own_account_share_corr"] = float(np.corrcoef(acc["share_tx"], acc["share_pos"])[0, 1])

    # 받는 거래에 양성이 없는 것이 이상한가
    n_in = tr.filter(pl.col("direction_wrt_bank") == 2).group_by("day").len().rows()
    rate_d = {int(d): y[day == d].mean() for d in np.unique(day)}
    ex = sum(n * rate_d[int(d)] for d, n in n_in)
    S["incoming"] = {"학습 구간 받는 거래": sum(n for _, n in n_in), "날짜": [int(d) for d, _ in n_in], "보내는 거래와 같은 비율일 때 기대 양성": ex,
                     "0건일 확률": float(np.exp(-ex))}

    # ---- 무작위 배정 검정
    draws = perm_pos(day, y, a.perm)
    tr = tr.with_columns(pl.concat_str(["payment_currency", "payment_format"], separator="|").alias("account×format"))
    chi = chi_test(tr, ["payment_currency", "payment_format", "account×format", "amount_decile", "hour_", "minute10", "dst_seen_bin",
                        "to_bank", "file_pos_decile", "bank_country", "entity_type"], draws, a.perm)
    kd = np.array([y[day == d].sum() for d in TRAIN]); nd_ = np.array([(day == d).sum() for d in TRAIN])
    c = stats.chi2_contingency(np.stack([kd, nd_ - kd]))
    chi = chi.vstack(pl.DataFrame([{"factor": "day(층화 없음, 근사)", "levels": 4, "chi2": float(c[0]), "null_mean": 3.0, "p_perm": float(c[1])}]))
    chi.write_csv(a.out / "t4_random_assignment_tests.csv"); print(chi, flush=True)
    cols = [c for g in ("basic", "hist", "rel") for c in G[g] if c not in G["constant_on_fit_days"]]
    fa = feature_auc(tr, y, cols, draws, a.perm)
    fa.write_csv(a.out / "t5_feature_auc_train.csv"); print(fa.head(8), flush=True)
    S["feature_auc"] = {"열 수": len(cols), "보정 후 최소 p": float(fa["p_adj_max"].min()), "보정 전 p<0.05 열": int((fa["p_raw"] < 0.05).sum()),
                        "우연 기대": 0.05 * len(cols)}

    # ---- 받는 계좌
    ps = set(tr.filter(pl.col("y") == 1)["dst"].to_list())
    seg = {"이력 0": [0], "학습 1~4": TRAIN, "내부 검증 5": [5], "평가 6~7": [6, 7]}
    rows = []
    for (n1, d1), (n2, d2) in combinations(seg.items(), 2):
        for who in ("src", "dst"):
            s1, s2 = (set(allf.filter(pl.col("day").is_in(d))[who]) for d in (d1, d2))
            p1, p2 = (set(allf.filter(pl.col("day").is_in(d) & (pl.col("y") == 1))[who]) for d in (d1, d2))
            rows.append({"구간1": n1, "구간2": n2, "계좌": who, "구간2 계좌 수": len(s2), "구간1에도 있음 비율": len(s1 & s2) / len(s2),
                         "구간2 양성 계좌 수": len(p2), "구간1에서도 양성": len(p1 & p2)})
    pl.DataFrame(rows).write_csv(a.out / "t6_account_overlap.csv")
    # 그 거래보다 이전에 양성이었던 수취 계좌 비율(양성 vs 전체) — 라벨 기반 설명용, 특성으로 쓰지 않음
    first = allf.filter(pl.col("y") == 1).group_by("dst").agg(pl.col("t").min().alias("t_first_pos"))
    pr = allf.select("tx_id", "day", "t", "y", "dst").join(first, on="dst", how="left").with_columns(
        (pl.col("t_first_pos") < pl.col("t")).fill_null(False).alias("prev")).filter(pl.col("day") >= 1)
    S["dst_previously_positive"] = {k: {"양성 중": float(x.filter(pl.col("y") == 1)["prev"].mean()), "양성 건수": int((x.filter(pl.col("y") == 1)["prev"]).sum()),
                                        "음성 중": float(x.filter(pl.col("y") == 0)["prev"].mean())}
                                    for k, x in (("학습 1~4", pr.filter(pl.col("day") <= 4)), ("5~7", pr.filter(pl.col("day") >= 5)))}
    S["positive_dst_unique"] = {"학습 양성": int(y.sum()), "고유 수취 계좌": len(ps)}

    # ---- 전체 시야
    keep = ["src", "dst", "from_bank_id", "to_bank_id", "payment_format", "payment_currency", "amount_paid", "day", "t", "is_laundering"]
    base = pl.scan_parquet(proc / "base.parquet").filter(pl.col("day") <= 4).select(
        "tx_id", *keep, pl.col("pattern_id").is_not_null().alias("has_pattern")).collect(engine="streaming")
    b14 = base.filter(pl.col("day") >= 1).with_columns(pl.col("payment_format").cast(pl.String),
                                                       pl.when(pl.col("from_bank_id") == 70).then(pl.lit("070")).otherwise(pl.lit("다른 은행")).alias("sender"))
    ff = b14.group_by("payment_format", "sender").agg(pl.len().alias("n"), pl.col("is_laundering").sum().alias("pos"),
                                                      (pl.col("has_pattern") & (pl.col("is_laundering") == 1)).sum().alias("pos_in_pattern"))
    ci = [cp(int(k), int(n)) for n, k in ff.select("n", "pos").rows()]
    ff = ff.with_columns((pl.col("pos") / pl.col("n") * 1e4).alias("rate_per_10k"), pl.Series("lo", [x[0] * 1e4 for x in ci]),
                         pl.Series("hi", [x[1] * 1e4 for x in ci])).sort("payment_format", "sender")
    ff.write_csv(a.out / "t7_format_by_sender_all_banks_train.csv"); print(ff, flush=True)
    # 매일 같은 거래가 반복되는 구조는 전체 은행에서도 같은가(day 2·3 은 주말이라 day 1 과 4 로 비교)
    kk = ["src", "dst", "payment_format", "payment_currency", "amount_paid"]
    k1 = b14.filter(pl.col("day") == 1).select(kk).unique()
    d4 = b14.filter(pl.col("day") == 4).join(k1.with_columns(pl.lit(1).alias("rep")), on=kk, how="left").with_columns(pl.col("rep").fill_null(0))
    S["all_banks_day4_seen_on_day1"] = d4.group_by("is_laundering", pl.col("has_pattern")).agg(pl.len().alias("n"), pl.col("rep").mean().alias("rep")) \
        .sort("is_laundering", "has_pattern").to_dicts()
    # 받는 계좌가 070 밖에서 자금세탁 거래를 했는가(라벨 기반 · 설명용)
    ob = base.filter((pl.col("from_bank_id") != 70) & (pl.col("to_bank_id") != 70) & (pl.col("is_laundering") == 1))
    bad = set(ob["src"].to_list()) | set(ob["dst"].to_list())
    q = b14.filter((pl.col("from_bank_id") == 70)).with_columns(pl.col("dst").is_in(list(bad)).alias("bad"))
    tb = [[int(((q["is_laundering"] == i) & (q["bad"] == j)).sum()) for j in (True, False)] for i in (1, 0)]
    fe = stats.fisher_exact(tb)
    S["dst_launders_elsewhere_day0_4"] = {"표[양성/음성][예/아니오]": tb, "양성 중": tb[0][0] / sum(tb[0]), "음성 중": tb[1][0] / sum(tb[1]),
                                          "오즈비": float(fe[0]), "p": float(fe[1])}
    del base, b14, d4, k1, q

    cnt = allf.group_by("day").agg(pl.len(), pl.col("y").sum()).sort("day").rows()
    rb = random_baseline([(f"day {d}", int(n), int(k)) for d, n, k in cnt if d >= 5])
    rb.write_csv(a.out / "t9_random_baseline.csv"); print(rb, flush=True)
    (a.out / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1, default=float), "utf-8")
    del allf

    # ---- 모델 신호: 070 시야 / 070 거래에 전체 시야 특성 / 012(양성 대조)
    res = []
    catc = G["categorical"].keys()
    res.append(lodo_test(tr, y, cols + G["mask"], catc, "070 · 070 시야 특성", a.model_perm))
    ids = tr["tx_id"].to_frame()
    fe_ = ids
    for g in ("tx", "static", "src", "dst", "pair", "snap"):
        fe_ = fe_.join(pl.scan_parquet(proc / f"env_A/f_{g}.parquet").join(ids.lazy(), on="tx_id", how="semi").collect(engine="streaming"),
                       on="tx_id", how="left", maintain_order="left")
    fe_ = fe_.with_columns(tr["day"])
    ac = [c for c in fe_.columns if c not in ("tx_id", "day")]
    res.append(lodo_test(fe_, y, ac, catc, "070 · 전체 시야 특성(env_A)", a.model_perm))
    fb = feature_auc(fe_, y, [c for c in ac if fe_[c].n_unique() > 1], draws, a.perm)
    fb.write_csv(a.out / "t5b_feature_auc_train_fullview.csv"); print(fb.head(8), flush=True)
    S["feature_auc_fullview"] = {"열 수": fb.height, "보정 후 최소 p": float(fb["p_adj_max"].min()), "보정 전 p<0.05 열": int((fb["p_raw"] < 0.05).sum())}
    del fe_
    D2 = ROOT / "outputs/wk1212_012A"
    G2 = json.loads((D2 / "feature_groups.json").read_text("utf-8"))
    F2 = pl.read_parquet(D2 / "features.parquet").join(pl.read_parquet(D2 / "labels.parquet"), on="tx_id", maintain_order="left") \
        .filter(pl.col("day").is_in(TRAIN))
    y2 = F2["is_laundering"].to_numpy().astype(np.int64)
    c2 = [c for g in ("basic", "hist", "rel", "mask") for c in G2[g]]
    res.append(lodo_test(F2, y2, c2, catc, "012 · 012 시야 특성(양성 대조)", a.model_perm))
    dr2 = perm_pos(F2["day"].to_numpy(), y2, 2000)
    f2 = feature_auc(F2, y2, [c for c in c2 if F2[c].n_unique() > 1], dr2, 2000)
    f2.write_csv(a.out / "t5c_feature_auc_train_012.csv"); print(f2.head(12), flush=True)
    pl.DataFrame(res).write_csv(a.out / "t8_model_signal_lodo.csv")
    S["model_signal"] = res

    (a.out / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1, default=float), "utf-8")
    print("끝", flush=True)


if __name__ == "__main__":
    main()
