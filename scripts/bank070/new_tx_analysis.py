"""처음 나온 거래 묶음(신규 여부) 사후 탐색 · 설명용 분석. 새 모델을 만들지 않고 학습도 하지 않는다.

키 = (보낸 은행 · 계좌, 받는 은행 · 계좌, 지급 금액 · 통화, 받은 금액 · 통화, 지급 방식), 모두 원본 문자열 그대로.
신규 = 그 은행이 관여한 거래 가운데 이전 날짜(같은 날 제외, 9/1부터)에 같은 키가 없음.
사용: PYTHONPATH=src python -B scripts/bank070/new_tx_analysis.py --csv <HI-Small_Trans.csv> --data-root <wk1212_*A 상위> --gine outputs/day1214 --out <폴더>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.baselines import bank070 as T  # noqa: E402
from whiteeye.evaluate import selected_mask  # noqa: E402

NAMES = ["ts", "fb", "fa", "tb", "ta", "ar", "cr", "ap", "cp", "fmt", "y"]
KEY = ["fb", "fa", "tb", "ta", "ap", "cp", "ar", "cr", "fmt"]
KEYS = {"전체 키(본 정의)": KEY, "금액 제외(계좌쌍 · 통화 · 방식)": ["fb", "fa", "tb", "ta", "cp", "cr", "fmt"], "계좌쌍만": ["fb", "fa", "tb", "ta"]}
GROUPS = {"9/2": (1, 1), "9/3": (2, 2), "9/4": (3, 3), "9/5": (4, 4), "학습 9/2~5": (1, 4), "내부검증 9/6": (5, 5), "9/7": (6, 6), "9/8": (7, 7), "평가 9/7~8": (6, 7)}


def load(csv, bank):
    lf = pl.scan_csv(csv, has_header=True, new_columns=NAMES, infer_schema=False, row_index_name="tx_id")
    return (lf.filter((pl.col("fb") == bank) | (pl.col("tb") == bank))
            .with_columns(day=pl.col("ts").str.slice(8, 2).cast(pl.Int32) - 1, y=pl.col("y").cast(pl.Int8), tx_id=pl.col("tx_id").cast(pl.Int64))
            .filter(pl.col("day") <= 7).collect(engine="streaming").sort("tx_id"))


def is_new(d, key):
    """그 키가 처음 나온 날짜 = 이 거래의 날짜이면 신규."""
    return d.select((pl.col("day") == pl.col("day").min().over(key))).to_series().to_numpy()


def ap_random_ties(blocks):
    """점수가 같은 묶음 안을 무작위로 섞을 때 AP의 정확한 기댓값. blocks = 점수 높은 순 [(건수, 양성 수), ...]"""
    P, n0, p0, s = sum(p for _, p in blocks), 0, 0, 0.0
    for n, p in blocks:
        if p:
            i = np.arange(1, n + 1)
            s += p / n * np.sum((p0 + 1 + (i - 1) * (p - 1) / max(n - 1, 1)) / (n0 + i))
        n0, p0 = n0 + n, p0 + p
    return float(s / P) if P else float("nan")


def blocks(y, s):
    return [(int((s == v).sum()), int(y[s == v].sum())) for v in np.unique(s)[::-1]]


def flag_row(y, f, day):
    s = f.astype(float)
    n1, p1, n, p = int(f.sum()), int(y[f].sum()), len(y), int(y.sum())
    r = dict(거래=n, 양성=p, 신규=n1, 신규_양성=p1, 반복=n - n1, 반복_양성=p - p1, 신규_양성률=p1 / n1 if n1 else None,
             반복_양성률=(p - p1) / (n - n1) if n > n1 else None, 양성률=p / n)
    if 0 < p < n:
        r.update(AP_동점무작위기대=ap_random_ties(blocks(y, s)), AP_sklearn_동점한덩어리=float(average_precision_score(y, s)), ROC_AUC=float(roc_auc_score(y, s)),
                 일별500_적중_동점무작위기대=T.expected_hits_random_ties(y, s, day, 500), 무작위_일별500=sum(min(1, 500 / (day == d).sum()) * y[day == d].sum() for d in np.unique(day)))
    return r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    for x in ("csv", "data-root", "gine", "out"):
        ap.add_argument(f"--{x}", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    w = lambda r, n: pl.DataFrame(r, infer_schema_length=None).write_csv(a.out / n, include_bom=True)  # noqa: E731
    t2, t3, t4, t5, t6, t7, info = [], [], [], [], [], [], {}
    for bank in ("070", "012"):
        d = load(a.csv, bank)
        lab = pl.read_parquet(a.data_root / f"wk1212_{bank}A/labels.parquet").with_columns(pl.col("tx_id").cast(pl.Int64))
        assert d.select("tx_id", pl.col("y").alias("is_laundering")).equals(lab.sort("tx_id"))        # 주말 데이터와 행 · 라벨이 같음
        y, day, tx = d["y"].to_numpy(), d["day"].to_numpy(), d["tx_id"].to_numpy()
        ach = (d["fmt"] == "ACH").to_numpy()
        F = {k: is_new(d, v) for k, v in KEYS.items()}
        for kn, f in F.items():
            for g, (lo, hi) in GROUPS.items():
                m = (day >= lo) & (day <= hi)
                t2.append(dict(은행=bank, 키=kn, 구간=g, **flag_row(y[m], f[m], day[m])))
        new = F["전체 키(본 정의)"]
        # 기록 길이를 맞춤: 이전 하루 · 이틀만 보고 판정(9/2의 신규가 많은 것이 이력 길이 때문인지)
        for L in (1, 2, 3):
            kd = d.select(KEY + ["day"]).unique()
            seen = np.zeros(len(y), bool)
            for g in range(1, L + 1):
                hit = d.select("tx_id", *KEY, "day").join(kd.with_columns(pl.col("day") + g), on=KEY + ["day"], how="semi")["tx_id"]
                seen |= np.isin(tx, hit.to_numpy())
            for g, (lo, hi) in GROUPS.items():
                m = (day >= max(lo, L)) & (day <= hi)
                if m.any():
                    r = flag_row(y[m], ~seen[m], day[m])
                    t3.append(dict(은행=bank, 이력일수=L, 구간=g, 주의="9/2부터 세지 못한 날 제외" if lo < L else "", **r))
        # 9/1~8 안에서 다시 나오는지(미래 포함, 생성 구조 설명용)와 지급 방식 교차
        rep = d.select((pl.col("day").n_unique().over(KEY) > 1)).to_series().to_numpy()
        for g, (lo, hi) in {"학습 9/2~5": (1, 4), "내부검증 9/6": (5, 5), "평가 9/7~8": (6, 7)}.items():
            m = (day >= lo) & (day <= hi)
            for nm, c in {"신규 · ACH": new & ach, "신규 · 비ACH": new & ~ach, "반복 · ACH": ~new & ach, "반복 · 비ACH": ~new & ~ach,
                          "다른 날에도 나옴(미래 포함)": rep, "하루에만 나옴(미래 포함)": ~rep}.items():
                k = m & c
                t4.append(dict(은행=bank, 구간=g, 집단=nm, 거래=int(k.sum()), 양성=int(y[k].sum()), 양성률=float(y[k].mean()) if k.any() else None))
            if 0 < y[m].sum():
                r = flag_row(y[m], (new & ach)[m], day[m])
                t2.append(dict(은행=bank, 키="전체 키 신규이면서 ACH", 구간=g, **r))
        # A 특성 중 무엇이 신규 여부를 대신하나(음성만, 학습일)
        f = pl.read_parquet(a.data_root / f"wk1212_{bank}A/features.parquet").with_columns(pl.col("tx_id").cast(pl.Int64)).sort("tx_id")
        assert (f["tx_id"].to_numpy() == tx).all()
        pc = f["pair_cnt"].to_numpy()
        for g, (lo, hi) in GROUPS.items():
            m = (day >= lo) & (day <= hi)
            z = np.nan_to_num(pc, nan=0) == 0
            t5.append(dict(은행=bank, 구간=g, 신규=int((m & new).sum()), 쌍이력0=int((m & z).sum()), 둘다=int((m & new & z).sum()), 신규인데_쌍이력있음=int((m & new & ~z).sum()),
                           쌍이력0인데_반복=int((m & z & ~new).sum()), 양성_신규=int(y[m & new].sum()), 양성_쌍이력0=int(y[m & z].sum()), 양성_둘다=int(y[m & new & z].sum()),
                           양성_신규인데_쌍이력있음=int(y[m & new & ~z].sum())))
        m = (day >= 1) & (day <= 4) & (y == 0)
        if 0 < new[m].sum() < m.sum():
            for c in f.columns:
                if c in ("tx_id", "day", "t") or not f[c].dtype.is_numeric():
                    continue
                v = f[c].cast(pl.Float64).to_numpy()[m]
                nn = np.isnan(v)
                u = roc_auc_score(new[m], np.where(nn, np.nanmin(v) - 1 if (~nn).any() else 0, v))
                t6.append(dict(은행=bank, 특성=c, 신규를_맞히는_AUC=round(max(u, 1 - u), 4), 방향="큰 값" if u >= .5 else "작은 값", null비율=float(nn.mean())))
        # 저장 점수(9/6~8)와 신규 여부
        R = ROOT / ("outputs/wk1212" if bank == "070" else "outputs/wk1212_012")
        runs = [(e, s, R / f"{e}_s{s}") for e in ("T01-basic", "T02-hist", "T03-rel", "C01-noformat", "C11-nodst", "E7-b1") for s in (42, 43, 44)] + [("B07-logreg", None, R / "B07-logreg")]
        if bank == "012":
            runs += [("GINE-local", s, a.gine / f"GINE-local_s{s}") for s in (42, 43)]
        for e, sd, p in runs:
            sc = pl.DataFrame({"tx_id": tx}).join(pl.read_parquet(p / "scores.parquet").with_columns(pl.col("tx_id").cast(pl.Int64)), on="tx_id", how="left", maintain_order="left")["score"].to_numpy()
            for g in ("내부검증 9/6", "평가 9/7~8"):
                lo, hi = GROUPS[g]
                m = (day >= lo) & (day <= hi)
                yy, ss, nn, dd, tt = y[m], sc[m], new[m], day[m], tx[m]
                assert not np.isnan(ss).any()
                r = dict(은행=bank, 모델=e, 시드=sd, 구간=g, AP=float(average_precision_score(yy, ss)), 신규=int(nn.sum()), 신규_양성=int(yy[nn].sum()))
                sel = selected_mask(ss, tt, dd, 500, "daily")
                s50 = selected_mask(ss, tt, dd, 50, "daily")
                r.update(상위500_신규수=int((sel & nn).sum()), 상위500_적중=int(yy[sel].sum()), 상위50_신규수=int((s50 & nn).sum()), 상위50_적중=int(yy[s50].sum()), 상위50_건수=int(s50.sum()))
                if nn.any():
                    r["AUC_점수가_신규를_구분(음성만)"] = float(roc_auc_score(nn[yy == 0], ss[yy == 0]))
                    r.update({"신규안_기저율": float(yy[nn].mean()), "신규안_AP": float(average_precision_score(yy[nn], ss[nn])), "신규안_AUC": float(roc_auc_score(yy[nn], ss[nn]))})
                    i = nn & ach[m]
                    if i.any() and 0 < yy[i].sum() < i.sum():
                        r.update({"신규ACH안_건수": int(i.sum()), "신규ACH안_기저율": float(yy[i].mean()), "신규ACH안_AP": float(average_precision_score(yy[i], ss[i])), "신규ACH안_AUC": float(roc_auc_score(yy[i], ss[i]))})
                    i = nn & ach[m] & (np.nan_to_num(pc[m], nan=0) == 0)
                    if 0 < yy[i].sum() < i.sum():
                        r.update({"신규ACH쌍이력0안_건수": int(i.sum()), "신규ACH쌍이력0안_양성": int(yy[i].sum()), "신규ACH쌍이력0안_AP": float(average_precision_score(yy[i], ss[i])), "신규ACH쌍이력0안_AUC": float(roc_auc_score(yy[i], ss[i]))})
                    # 양성보다 위에 있는 음성 중 반복 거래 비율
                    med = np.median(ss[yy == 1])
                    ab = (yy == 0) & (ss > med)
                    r.update(중앙양성위_음성=int(ab.sum()), 중앙양성위_음성중_신규=int((ab & nn).sum()))
                t7.append(r)
        if bank == "012":
            tm = [json.loads((R / f"T03-rel_s{s}/train_metrics.json").read_text("utf-8"))["gain_share"] for s in (42, 43, 44)]
            ks = sorted({k for t in tm for k in t}, key=lambda k: -np.mean([t.get(k, 0) for t in tm]))
            w([dict(특성=k, gain비중_평균=float(np.mean([t.get(k, 0) for t in tm]))) for k in ks], "t2g_012_T03_gain.csv")
        # 무작위 동점 처리 기댓값 검산(모의 2,000회)
        m = day >= 6
        if new[m].any():
            rng = np.random.default_rng(0)
            sim = [average_precision_score(y[m], new[m] + rng.random(m.sum()) * .5) for _ in range(2000)]
            info[bank] = dict(AP_모의평균=float(np.mean(sim)), AP_95=[float(x) for x in np.quantile(sim, [.025, .975])])
    w(t2, "t2a_new_flag_by_day.csv"), w(t3, "t2b_new_flag_fixed_history.csv"), w(t4, "t2c_new_by_format.csv"), w(t5, "t2d_new_vs_paircnt.csv")
    w(t6, "t2e_feature_predicts_new.csv"), w(t7, "t2f_saved_scores_vs_new.csv")
    (a.out / "t2_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf-8")
    print(info)


if __name__ == "__main__":
    main()
