"""신규 거래 사후 탐색 2: 신규만 · 신규+ACH만 쓴 기준선, 신규/반복 집단별 모델 성능, 점수의 신규 의존도, 001 자료.

신규 정의는 new_tx_analysis.py 와 같다(이전 날짜에 같은 9열 묶음이 없음). 9/7~8을 보고 찾은 특성이라 모두 사후 탐색 · 설명용이다.
사용: PYTHONPATH=src python -B scripts/bank070/new_tx_dependence.py --csv <HI-Small_Trans.csv> --extra outputs/day1214 --out <폴더> [--banks 001 012 070]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]
from new_tx_analysis import GROUPS, KEY, ap_random_ties, blocks, is_new, load  # noqa: E402
from whiteeye.baselines import bank070 as T  # noqa: E402
from whiteeye.evaluate import selected_mask  # noqa: E402

TAG = "사후 탐색"
KS = (50, 100, 500)


def pct_rank(s, day):
    """그날 안의 상위 백분위(0 = 1등, 1 = 꼴찌, 동점은 평균 순위)."""
    r = np.empty(len(s))
    for d in np.unique(day):
        i = np.flatnonzero(day == d)
        r[i] = (rankdata(-s[i]) - 1) / max(len(i) - 1, 1)
    return r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    for x in ("csv", "extra", "out"):
        ap.add_argument(f"--{x}", type=Path, required=True)
    ap.add_argument("--banks", nargs="+", default=["001", "012", "070"])
    a = ap.parse_args()
    base, data, perf, dist = [], [], [], []
    for bank in a.banks:
        d = load(a.csv, bank)
        y, day, tx, ach = d["y"].to_numpy(), d["day"].to_numpy(), d["tx_id"].to_numpy(), (d["fmt"] == "ACH").to_numpy()
        new = is_new(d, KEY)
        del d
        flags = {"신규": new, "신규+ACH": new & ach, "ACH만(참고)": ach}
        for g, (lo, hi) in GROUPS.items():
            m = (day >= lo) & (day <= hi)
            n, p, n1, p1 = int(m.sum()), int(y[m].sum()), int((m & new).sum()), int(y[m & new].sum())
            data.append({"표기": TAG, "은행": bank, "구간": g, "거래": n, "양성": p, "신규": n1, "신규_비율": n1 / n, "양성중_신규비율": p1 / p if p else None, "신규중_양성비율": p1 / n1 if n1 else None,
                         "반복중_양성비율": (p - p1) / (n - n1) if n > n1 else None, "양성": p, "신규_양성": p1, "반복_양성": p - p1, "양성중_ACH비율": float(ach[m & (y == 1)].mean()) if p else None})
            if not p:
                continue
            for nm, f in flags.items():
                s, yy, dd, tt = f[m].astype(float), y[m], day[m], tx[m]
                r = {"표기": TAG, "은행": bank, "구간": g, "기준선": nm, "거래": n, "양성": p, "해당": int(s.sum()), "해당_양성": int(yy[s == 1].sum()), "AP_동점한덩어리": float(average_precision_score(yy, s)),
                     "AP_동점무작위기대": ap_random_ties(blocks(yy, s)), "무작위AP": ap_random_ties([(n, p)]), "AP_거래번호순": float(average_precision_score(yy, np.lexsort((tt, -s)).argsort() * -1.0))}
                for k in KS:
                    r[f"발견@{k}_거래번호순"] = int(yy[selected_mask(s, tt, dd, k, "daily")].sum())
                    r[f"발견@{k}_동점무작위기대"] = T.expected_hits_random_ties(yy, s, dd, k)
                    r[f"발견@{k}_무작위"] = float(sum(yy[dd == q].sum() * min(1, k / (dd == q).sum()) for q in np.unique(dd)))
                base.append(r)
        R = {"070": ROOT / "outputs/wk1212", "012": ROOT / "outputs/wk1212_012"}.get(bank)
        if R is None:
            continue
        runs = [(e, s, R / f"{e}_s{s}") for e in ("T01-basic", "T02-hist", "T03-rel", "C11-nodst") for s in (42, 43, 44)] + [("B07-logreg", None, R / "B07-logreg")]
        if bank == "012":
            runs += [("N1-nopair", s, a.extra / f"nopair012/N1-nopair_s{s}") for s in (42, 43, 44)] + [("GINE-local", s, a.extra / f"GINE-local_s{s}") for s in (42, 43)]
        for e, sd, f in runs:
            if not (f / "scores.parquet").exists():
                print("점수 없음", f)
                continue
            sc = pl.DataFrame({"tx_id": tx}).join(pl.read_parquet(f / "scores.parquet").with_columns(pl.col("tx_id").cast(pl.Int64)), on="tx_id", how="left", maintain_order="left")["score"].to_numpy()
            for g in ("내부검증 9/6", "평가 9/7~8"):
                lo, hi = GROUPS[g]
                m = (day >= lo) & (day <= hi)
                yy, s, dd, tt, nn, hh = y[m], sc[m], day[m], tx[m], new[m], ach[m]
                top = {k: selected_mask(s, tt, dd, k, "daily") for k in KS}
                pr = pct_rank(s, dd)
                for nm, i in {"전체": np.ones(len(yy), bool), "신규": nn, "반복": ~nn, "신규+ACH": nn & hh}.items():
                    n, p = int(i.sum()), int(yy[i].sum())
                    r = {"표기": TAG, "은행": bank, "모델": e, "시드": sd, "구간": g, "집단": nm, "거래": n, "양성": p}
                    if 0 < p < n:
                        r.update({"AP": float(average_precision_score(yy[i], s[i])), "무작위AP": ap_random_ties([(n, p)]), "ROC_AUC": float(roc_auc_score(yy[i], s[i]))})
                    for k in KS:
                        r[f"전체상위{k}에_든_거래"], r[f"전체상위{k}에_든_양성"] = int((top[k] & i).sum()), int(yy[top[k] & i].sum())
                    perf.append(r)
                for nm, i in {"신규 양성": nn & (yy == 1), "신규 음성": nn & (yy == 0), "반복 음성": ~nn & (yy == 0), "반복 양성": ~nn & (yy == 1)}.items():
                    if i.any():
                        q = np.quantile(pr[i], [.1, .25, .5, .75, .9])
                        dist.append({"표기": TAG, "은행": bank, "모델": e, "시드": sd, "구간": g, "집단": nm, "거래": int(i.sum()), **{f"상위백분위_{a_}": float(b) for a_, b in zip(("10%", "25%", "중앙", "75%", "90%"), q)},
                                     "상위5%안_비율": float((pr[i] <= .05).mean())})
    for nm, t in (("t2h_data_by_bank", data), ("t2i_baseline_new_only", base), ("t2j_model_by_group", perf), ("t2k_score_dist", dist)):
        pl.DataFrame(t, infer_schema_length=None).write_csv(a.out / f"{nm}.csv", include_bom=True)
    print("끝")


if __name__ == "__main__":
    main()
