"""전종문 D07 추가 특성(이력 36 + 관계 8)을 공통 Parquet 으로 다시 계산해 점검한다.

- 전종문 `d07_features.py` 를 고치지 않고 import 해서 같은 함수(feature_columns)로 계산한다.
- day 0~5 거래만 넣는다(9/1 이력, 9/2~5 학습, 9/6 내부 검증). Val·Test 는 읽지 않는다.
  특성은 '대상 시각보다 엄격히 이전' 거래만 쓰므로 day 0~5 만 넣어도 day 1~5 행의 값은 전체 실행과 같다.
- 열마다: 상수 여부, 0 비율, 학습 구간 단변량 AUC·AP(방향 무관), 날짜별 평균(log1p) 추세,
  양성·음성 중앙값. 그리고 표본(학습 양성 전부 + 음성 10만)으로 열 간 Spearman 상관.

실행:
  python -I -X utf8 scripts/check_d07_features.py --d07 <전종문 scripts 폴더> --data <공통 패키지> --out docs/eda_common_v1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d07", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.d07)
    import d07_features as ext  # noqa: E402  (전종문 원본 모듈)

    t0 = time.time()
    base = os.path.join(a.data, "processed/HI-Small/base.parquet")
    cols = ["tx_id", "src", "dst", "day", "t", "amount_paid", "amount_received",
            "payment_currency", "receiving_currency", "is_laundering"]
    df = (pl.scan_parquet(base).filter(pl.col("day") <= 5).select(cols)
          .sort("day", "t", "tx_id").collect())
    n_nodes = 515_088
    day = df["day"].to_numpy()
    y = df["is_laundering"].to_numpy().astype(np.int64)
    train = np.flatnonzero((day >= 1) & (day <= 4))
    arrays = {"src": df["src"].to_numpy().astype(np.int32), "dst": df["dst"].to_numpy().astype(np.int32),
              "t": df["t"].to_numpy().astype(np.int32), "train_rows": train}
    edges = df.select("payment_currency", "receiving_currency", "amount_paid", "amount_received")
    ytr = y[train]
    rng = np.random.default_rng(0)
    neg = train[ytr == 0]
    samp = np.r_[train[ytr == 1], rng.choice(neg, 100_000, replace=False)]
    print(f"loaded {len(df):,} rows {time.time()-t0:.0f}s", flush=True)

    rows, sample_mat, names = [], [], []
    for group, name, values, binary in ext.feature_columns(edges, arrays, n_nodes):
        v = values.astype(np.float64)
        lv = v if binary else np.log1p(v)
        tr = lv[train]
        auc = roc_auc_score(ytr, tr)
        apv = max(average_precision_score(ytr, tr), average_precision_score(ytr, -tr))
        by_day = {int(d): round(float(lv[day == d].mean()), 4) for d in range(1, 6)}
        rows.append({
            "group": group, "name": name, "binary": bool(binary),
            "n_unique_train": int(np.unique(tr).size), "zero_share_train_pct": round(100 * float((v[train] == 0).mean()), 2),
            "auc_train": round(float(auc), 4), "auc_dir": "높을수록 양성" if auc >= 0.5 else "낮을수록 양성",
            "auc_abs": round(float(max(auc, 1 - auc)), 4), "ap_train": round(float(apv), 5),
            "median_raw_pos": float(np.median(v[train][ytr == 1])), "median_raw_neg": float(np.median(v[train][ytr == 0])),
            "mean_log1p_by_day": by_day,
            "day5_minus_day1_in_train_sd": round(float((by_day[5] - by_day[1]) / (tr.std() or 1)), 3),
        })
        sample_mat.append(lv[samp].astype(np.float32))
        names.append(name)
        print(f"{name} {time.time()-t0:.0f}s", flush=True)

    M = np.vstack(sample_mat).T
    R = np.corrcoef(np.apply_along_axis(rankdata, 0, M), rowvar=False)
    pairs = [{"a": names[i], "b": names[j], "spearman": round(float(R[i, j]), 3)}
             for i in range(len(names)) for j in range(i + 1, len(names)) if abs(R[i, j]) >= 0.9]
    out = {"source": "전종문 d07_features.feature_columns (원본 그대로 import), 공통 base.parquet day 0~5",
           "base_rate_train_ap": round(float(ytr.mean()), 5), "n_features": len(rows),
           "features": rows, "high_corr_pairs_abs_ge_0.9": sorted(pairs, key=lambda p: -abs(p["spearman"])),
           "corr_sample": "학습 양성 1,677 + 음성 100,000 (seed 0)", "runtime_sec": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, "d07_feature_check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    np.save(os.path.join(a.out, "_corr_tmp.npy"), R)  # 임시(커밋 안 함)
    print("done", out["runtime_sec"])


if __name__ == "__main__":
    main()
