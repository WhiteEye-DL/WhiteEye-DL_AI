"""analyze_bias.py 보충: (가) 학습 구간에서 눈에 띈 특성이 9/6 에서도 같은 방향인지, (나) 반복 주기별 양성 비율,
(다) 012 에서 '한 번뿐인 거래' 라는 합성 데이터 구조만으로 얼마나 찾는지. 설명용이며 모델 · 설정 선택에 쓰지 않는다.

사용: PYTHONPATH=src python scripts/bank070/analyze_extra.py --out <결과 폴더> [--raw <원본 폴더>]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_bias import KEY, ROOT, TRAIN, ap_auc, feature_auc, perm_pos, rate_table  # noqa: E402
from whiteeye.data import bank070 as B  # noqa: E402
from whiteeye.utils import data_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--raw", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    raw = (a.raw or data_path("raw")) / "HI-Small_Trans.csv"
    S = {}
    D = ROOT / "outputs/wk1212_070A"
    G = json.loads((D / "feature_groups.json").read_text("utf-8"))
    F = pl.read_parquet(D / "features.parquet").join(pl.read_parquet(D / "labels.parquet"), on="tx_id", maintain_order="left")
    cols = [c for g in ("basic", "hist", "rel") for c in G[g] if c not in G["constant_on_fit_days"]]

    # (가) 다른 날짜에서 되풀이되는가
    late = F.filter(pl.col("day") == 5)
    cl = [c for c in cols if late[c].n_unique() > 1]
    y = late["is_laundering"].to_numpy().astype(np.int64)
    rep = feature_auc(late, y, cl, perm_pos(late["day"].to_numpy(), y, 10000), 10000)
    tr = pl.read_csv(a.out / "t5_feature_auc_train.csv").select("feature", pl.col("auc_within_day").alias("auc_day1_4"),
                                                                pl.col("p_adj_max").alias("p_adj_day1_4"))
    j = tr.join(rep.rename({"auc_within_day": "auc_day5", "p_raw": "p_raw_day5", "p_adj_max": "p_adj_day5"}).drop("z", "null_sd"),
                on="feature", how="left")
    j.write_csv(a.out / "t5d_feature_auc_replication.csv")
    print(j.head(6))
    k = j.drop_nulls()
    S["replication"] = {"상관(학습 AUC 편차, 9/6 AUC 편차)": float(np.corrcoef(k["auc_day1_4"], k["auc_day5"])[0, 1]),
                        "src_out_amt_mean": j.filter(pl.col("feature") == "src_out_amt_mean").to_dicts()[0],
                        "9/6 보정 후 최소 p": float(rep["p_adj_max"].min())}

    # (나) 반복 주기
    tx = B.load_bank_raw(raw, "070").filter(pl.col("from_bank") == "070").with_columns(pl.col("is_laundering").alias("y"))
    cyc = tx.group_by(KEY).agg(pl.col("day").sort().cast(pl.String).str.join(",").alias("days"))
    c = rate_table(tx.join(cyc, on=KEY, how="left"), "days", "나타난 날")
    c.write_csv(a.out / "t10_recurrence_cycle_rate.csv")
    print(c)

    # (다) 012: 과거에 똑같은 거래가 있었는지(엄격히 이전)만 보는 규칙
    t2 = B.load_bank_raw(raw, "012").sort("t")
    t2 = t2.with_columns(pl.col("t").min().over(KEY).alias("t0")).with_columns((pl.col("t0") < pl.col("t")).alias("seen"),
                                                                                (pl.col("payment_format") == "ACH").alias("ach"))
    d = t2.filter(pl.col("day").is_in(TRAIN))
    g = d.group_by("ach", "seen").agg(pl.len().alias("n"), pl.col("is_laundering").sum().alias("pos")).sort("ach", "seen")
    g.with_columns((pl.col("pos") / pl.col("n")).alias("rate")).write_csv(a.out / "t11_012_one_off_rule.csv")
    print(g)
    yy = d["is_laundering"].to_numpy()
    for n, s in (("ACH 여부만", d["ach"]), ("처음 나온 거래 여부만", ~d["seen"]), ("ACH 이면서 처음 나온 거래", d["ach"] & ~d["seen"])):
        S[f"012 규칙: {n}"] = {k: float(v) for k, v in ap_auc(yy, s.cast(pl.Float64).to_numpy()).items() if k in ("average_precision", "roc_auc")}
    S["012 기저율(day 1~4)"] = float(yy.mean())
    d0 = tx.sort("t").with_columns(pl.col("t").min().over(KEY).alias("t0")).filter(pl.col("day").is_in(TRAIN))
    S["070 처음 나온 거래 여부만"] = ap_auc(d0["y"].to_numpy(), (d0["t0"] >= d0["t"]).cast(pl.Float64).to_numpy())
    print(json.dumps(S, ensure_ascii=False, indent=1, default=float))
    (a.out / "summary_extra.json").write_text(json.dumps(S, ensure_ascii=False, indent=1, default=float), "utf-8")


if __name__ == "__main__":
    main()
