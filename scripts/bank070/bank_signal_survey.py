"""은행별 관측 시야에 학습 가능한 신호가 있는지 훑는 진단(방향 변경안이 아니라 한계 설명 · 판단 자료).

- 은행 ID 는 원본 문자열. 은행마다 관여 거래만 남긴 뒤 그 안에서 특성을 다시 계산한다(시나리오 A 조건).
- 특성: 거래 정보 + 거래 시각보다 엄격히 이전(같은 분 제외)의 계좌 · 계좌쌍 건수 · 24시간 건수 · 고유 상대 수 · 직전 간격 · 평균 금액.
- 학습 9/2~5, 채점은 9/6(내부 검증)만. 평가 9/7~8 은 건수만 세고 점수를 계산하지 않는다.
  조기 종료에 9/6 을 쓰지 않으려고 학습 안에서 9/5 를 떼어 반복 수를 정하고, 9/2~5 로 다시 학습한 뒤 9/6 을 한 번 잰다.
- 무작위 기준: AP 는 같은 양성 수의 무작위 순위 2,000회, Recall@K 는 초기하 분포.

사용: python scripts/bank070/bank_signal_survey.py --csv HI-Small_Trans.csv --out out_dir [--top 25]
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score

DAY = 1440
PARAMS = dict(objective="binary", num_leaves=31, min_child_samples=100, reg_lambda=10, learning_rate=0.05,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
CATS = ["fmt", "pcur", "rcur"]


def load(csv):
    df = pl.read_csv(csv, infer_schema_length=0, new_columns=["ts", "fb", "fa", "tb", "ta", "recv", "rcur", "paid", "pcur", "fmt", "y"])
    t = pl.col("ts").str.strptime(pl.Datetime("us"), "%Y/%m/%d %H:%M")
    df = df.with_row_index("tx_id").with_columns(
        ((t - pl.datetime(2022, 9, 1)).dt.total_minutes()).cast(pl.Int64).alias("t"),
        pl.col("recv").cast(pl.Float64), pl.col("paid").cast(pl.Float64), pl.col("y").cast(pl.Int8),
        *[pl.col(c).cast(pl.Categorical) for c in CATS])
    keys = pl.concat([df.select((pl.col("fb") + ":" + pl.col("fa")).alias("k")), df.select((pl.col("tb") + ":" + pl.col("ta")).alias("k"))])["k"].unique().sort()
    m = pl.DataFrame({"k": keys, "i": np.arange(len(keys), dtype=np.int64)})
    df = (df.with_columns((pl.col("fb") + ":" + pl.col("fa")).alias("ks"), (pl.col("tb") + ":" + pl.col("ta")).alias("kd"))
          .join(m.rename({"k": "ks", "i": "src"}), on="ks", how="left").join(m.rename({"k": "kd", "i": "dst"}), on="kd", how="left")
          .drop("ks", "kd", "ts").with_columns((pl.col("t") // DAY).alias("day")).sort("tx_id"))
    return df


BIG = 1 << 20


def prior(ev_key, ev_t, q_key, q_t, window=None, val=None):
    """q 의 (key, t) 마다 ev 중 같은 key 이고 시각이 t 보다 엄격히 이른 것의 건수(또는 val 합), 직전 시각."""
    code = ev_key * BIG + ev_t
    o = np.argsort(code, kind="stable")
    code = code[o]
    hi = np.searchsorted(code, q_key * BIG + q_t, "left")
    lo = np.searchsorted(code, q_key * BIG + (np.maximum(q_t - window, 0) if window else 0), "left")
    cnt = hi - lo
    last = np.where(cnt > 0, q_t - (code[np.maximum(hi - 1, 0)] - q_key * BIG), -1) if len(code) else np.full(len(q_t), -1)
    if val is None:
        return cnt, last
    cs = np.concatenate([[0.0], np.cumsum(val[o])])
    return cnt, last, cs[hi] - cs[lo]


def features(v):
    s, d, t = v["src"].to_numpy(), v["dst"].to_numpy(), v["t"].to_numpy()
    amt = np.log1p(v["paid"].to_numpy())
    n = int(max(s.max(), d.max())) + 1
    pair, rev = s * n + d, d * n + s
    _, pair = np.unique(np.concatenate([pair, rev]), return_inverse=True)
    pair, rev = pair[:len(s)].astype(np.int64), pair[len(s):].astype(np.int64)
    X = {"log_paid": amt, "log_recv": np.log1p(v["recv"].to_numpy()), "is_int": (v["paid"].to_numpy() % 1 == 0).astype(float),
         "cross_cur": (v["pcur"].cast(pl.String) != v["rcur"].cast(pl.String)).to_numpy().astype(float),
         "same_bank": (v["fb"] == v["tb"]).to_numpy().astype(float), "self_tx": (s == d).astype(float), "hour": (t % DAY) // 60}
    for name, ek, qk in [("s_out", s, s), ("d_in", d, d), ("s_in", d, s), ("d_out", s, d), ("pair", pair, pair), ("rev", pair, rev)]:
        c, last, sm = prior(ek, t, qk, t, val=amt)
        X[name + "_cnt"], X[name + "_last"], X[name + "_mean"] = c, last, np.where(c > 0, sm / np.maximum(c, 1), -1)
        X[name + "_cnt24"] = prior(ek, t, qk, t, window=DAY)[0]
        X[name + "_damt"] = np.where(c > 0, amt - sm / np.maximum(c, 1), 0)
    first = pl.DataFrame({"p": pair, "s": s, "d": d, "t": t}).group_by("p").agg(pl.col("s").first(), pl.col("d").first(), pl.col("t").min())
    X["s_uniq_dst"] = prior(first["s"].to_numpy(), first["t"].to_numpy(), s, t)[0]
    X["d_uniq_src"] = prior(first["d"].to_numpy(), first["t"].to_numpy(), d, t)[0]
    out = pl.DataFrame({k: np.asarray(a, dtype=np.float32) for k, a in X.items()})
    return out.with_columns(*[v[c].to_physical().cast(pl.Int32).alias(c) for c in CATS]).to_pandas()


def rand_ap(n, p, reps=2000, seed=0):
    r = np.random.default_rng(seed)
    out = np.empty(reps)
    for i in range(reps):
        pos = np.sort(r.choice(n, p, replace=False)) + 1
        out[i] = np.mean(np.arange(1, p + 1) / pos)
    return out


def survey(v, bank, seeds=(42, 43, 44)):
    v = v.filter(pl.col("day") <= 7).sort("t", "tx_id")
    day, y = v["day"].to_numpy(), v["y"].to_numpy()
    ach = (v["fmt"].cast(pl.String) == "ACH").to_numpy()
    tr, iv, ev = (day >= 1) & (day <= 4), day == 5, (day >= 6) & (day <= 7)
    r = dict(bank=bank, n_train=int(tr.sum()), pos_train=int(y[tr].sum()), n_inner=int(iv.sum()), pos_inner=int(y[iv].sum()),
             n_eval=int(ev.sum()), pos_eval=int(y[ev].sum()), pos_ach_share=float(ach[(y == 1) & (tr | iv)].mean()),
             pos_out_share=float((v["fb"] == bank).to_numpy()[(y == 1) & (tr | iv)].mean()) if bank else None,
             own_accounts=int(pl.concat([v.filter(pl.col("fb") == bank)["src"], v.filter(pl.col("tb") == bank)["dst"]]).n_unique()) if bank else None)
    X = features(v)
    fit, es = tr & (day <= 3), day == 4
    ps = []
    for sd in seeds:
        m = lgb.LGBMClassifier(**PARAMS, n_estimators=600, random_state=sd)
        m.fit(X[fit], y[fit], eval_set=[(X[es], y[es])], eval_metric="average_precision", categorical_feature=CATS,
              callbacks=[lgb.early_stopping(80, verbose=False, first_metric_only=True)])
        m2 = lgb.LGBMClassifier(**PARAMS, n_estimators=max(m.best_iteration_ or 1, 1), random_state=sd).fit(X[tr], y[tr], categorical_feature=CATS)
        ps.append(m2.predict_proba(X[iv])[:, 1])
    yi, n, p = y[iv], int(iv.sum()), int(y[iv].sum())
    aps = [average_precision_score(yi, q) for q in ps]
    ra = rand_ap(n, p)
    r.update(ap_inner=float(np.mean(aps)), ap_inner_min=float(min(aps)), ap_inner_max=float(max(aps)), ap_random=float(ra.mean()),
             ap_random_p975=float(np.quantile(ra, .975)), lift=float(np.mean(aps) / ra.mean()), p_random=float((ra >= np.mean(aps)).mean()))
    for k in (500, max(1, round(.01 * n))):
        k = min(k, n)
        h = [int(yi[np.argsort(-q, kind="stable")[:k]].sum()) for q in ps]
        lab = "r500" if k == min(500, n) and "tp_r500" not in r else "r1pct"
        r["k_" + lab], r["tp_" + lab] = k, float(np.mean(h))
        r["rand_tp_" + lab], r["rand_hi_" + lab] = float(k * p / n), int(hypergeom.ppf(.975, n, p, k))
    for k in (50, 100, 200):
        r[f"tp_{k}"] = float(np.mean([int(yi[np.argsort(-q, kind="stable")[:k]].sum()) for q in ps]))
    na = ~ach[iv]
    if yi[na].sum() >= 3:
        r["ap_nonach"], r["prev_nonach"], r["pos_nonach"] = float(np.mean([average_precision_score(yi[na], q[na]) for q in ps])), float(yi[na].mean()), int(yi[na].sum())
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True), ap.add_argument("--out", required=True), ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--min-train", type=int, default=30), ap.add_argument("--min-inner", type=int, default=10)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = load(a.csv)
    print("loaded", df.shape, round(time.time() - t0), "s", flush=True)
    p = df.filter(pl.col("day").is_between(1, 5))
    both = pl.concat([p.select(pl.col("fb").alias("bank"), "tx_id", "day", "y"), p.select(pl.col("tb").alias("bank"), "tx_id", "day", "y")]).unique(["bank", "tx_id"])
    cnt = both.group_by("bank").agg(pl.len().alias("n"), pl.col("y").filter(pl.col("day") <= 4).sum().alias("pos_train"),
                                    pl.col("y").filter(pl.col("day") == 5).sum().alias("pos_inner")).sort("pos_train", "bank", descending=[True, False])
    cnt.write_csv(out / "bank_counts_9_2_to_9_6.csv")
    banks = cnt.filter((pl.col("pos_train") >= a.min_train) & (pl.col("pos_inner") >= a.min_inner))["bank"].to_list()[:a.top]
    banks = list(dict.fromkeys(["070", "012", *banks]))
    del both, p
    rows = []
    for b in banks:
        t1 = time.time()
        rows.append(survey(df.filter((pl.col("fb") == b) | (pl.col("tb") == b)), b))
        print(json.dumps(rows[-1]), round(time.time() - t1), "s", flush=True)
        (out / "survey.json").write_text(json.dumps(rows, indent=1))
    pl.DataFrame(rows, infer_schema_length=None).write_csv(out / "survey.csv")
