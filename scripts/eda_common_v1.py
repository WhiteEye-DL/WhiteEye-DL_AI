"""공통 데이터(common_v1) 독립 EDA — 전처리 근거 확인용.

입력: 팀 공통 데이터 패키지(HI-Small-892825fe-bdbf752d)의 base.parquet · tx_groups.parquet
      (원본 CSV 가 아니라 팀이 공유한 Parquet 을 쓴다. 원본 데이터는 결과에 넣지 않는다)
출력: --out 폴더에 eda_summary.json, 표 CSV, 그림 PNG

구간 구분 (common_v1, day 0 = 2022-09-01)
- 이력 계산 구간 : day 0 (9/1)      — 라벨 집계는 참고로만
- 학습 구간      : day 1~4 (9/2~5) — 전처리 판단의 근거는 이 구간 (이력은 day 0 부터 '엄격히 이전' 거래만)
- 내부 검증      : day 5 (9/6)     — 별도 집계
- Val(9/7~8) · Test(9/9~10)       — 라벨을 보지 않는다(거래 수만). 실패 분석은 compare_lgbm_dl.py 결과를 따로 쓴다
- 데이터 전체 소개(라벨 포함)는 'overall' 절에만 둔다.

실행:
  python -X utf8 scripts/eda_common_v1.py --data <패키지 폴더> --out docs/eda_common_v1
메모리: 필요한 열만 day<=5 로 읽어 약 2 GB 이하.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DAY_MIN = 1440  # t 는 9/1 00:00 기준 분
SEG = {"hist_d0": [0], "train_d1_4": [1, 2, 3, 4], "inner_d5": [5]}
HUB_MIN_TX = 1000  # 대형 허브 계좌 기준: day 0~4 송수신 합 1,000건 이상 (기존 실패 분석과 같은 기준)


def skew(x):
    x = np.asarray(x, dtype=float)
    m, s = x.mean(), x.std()
    return float(((x - m) ** 3).mean() / s ** 3) if s > 0 else 0.0


def rate_table(df, col, label="is_laundering"):
    g = df.groupby(col, observed=True)[label].agg(n="size", pos="sum")
    g["pos_rate_pct"] = 100 * g["pos"] / g["n"]
    g["share_of_pos_pct"] = 100 * g["pos"] / max(g["pos"].sum(), 1)
    g["share_of_tx_pct"] = 100 * g["n"] / g["n"].sum()
    return g.sort_values("n", ascending=False)


def prior_count_same_key(keys, times):
    """정렬 없이 받은 (key, t) 각 행에 대해, 같은 key 에서 t 보다 '엄격히 이전' 행의 수."""
    order = np.lexsort((times, keys))
    k, tt = keys[order], times[order]
    n = len(k)
    start = np.r_[0, np.flatnonzero(k[1:] != k[:-1]) + 1]
    grp = np.repeat(np.arange(len(start)), np.diff(np.r_[start, n]))
    pos_in_grp = np.arange(n) - start[grp]
    # 같은 시각(같은 분) 행은 서로의 '이전'이 아님 → 같은 (key,t) 블록의 첫 위치까지만 센다
    first_same = np.r_[0, np.flatnonzero((k[1:] != k[:-1]) | (tt[1:] != tt[:-1])) + 1]
    blk = np.repeat(first_same, np.diff(np.r_[first_same, n]))
    cnt = blk - start[grp]
    out = np.empty(n, dtype=np.int64)
    out[order] = cnt
    return out


def count_in_window(keys, times, q_keys, q_times, window):
    """각 질의 (q_key, q_t) 에 대해 같은 key 의 이벤트 중 q_t - window <= t < q_t 인 수."""
    order = np.lexsort((times, keys))
    k, tt = keys[order], times[order]
    # key 별로 시간축을 분리하기 위해 key * BIG + t 로 1차원 정렬 값 생성
    big = float(times.max() - times.min() + window + 10)
    v = k.astype(np.float64) * big + (tt - times.min())
    qv_hi = q_keys.astype(np.float64) * big + (q_times - times.min())
    qv_lo = qv_hi - window
    return np.searchsorted(v, qv_hi, side="left") - np.searchsorted(v, qv_lo, side="left")


def last_event_gap(keys, times, q_keys, q_times):
    """같은 key 의 이벤트 중 q_t 보다 엄격히 이전인 마지막 이벤트까지의 간격(분). 없으면 NaN."""
    order = np.lexsort((times, keys))
    k, tt = keys[order], times[order]
    big = float(times.max() - times.min() + 10)
    v = k.astype(np.float64) * big + (tt - times.min())
    qv = q_keys.astype(np.float64) * big + (q_times - times.min())
    idx = np.searchsorted(v, qv, side="left") - 1
    ok = idx >= 0
    ok[ok] = k[idx[ok]] == q_keys[ok]
    gap = np.full(len(q_keys), np.nan)
    gap[ok] = q_times[ok] - tt[idx[ok]]
    return gap


def bucket(x, edges, labels):
    return pd.cut(x, bins=edges, labels=labels, right=True, include_lowest=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="공통 데이터 패키지 폴더(processed/ · derived/ 가 있는 곳)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    P = a.data
    base_path = os.path.join(P, "processed/HI-Small/base.parquet")
    R = {"data_package": os.path.basename(os.path.normpath(P)),
         "inputs": {"base.parquet": base_path.replace(P, "<DATA>"), "tx_groups.parquet": "<DATA>/derived/HI-Small/tx_groups.parquet"},
         "segments": {"hist_d0": "9/1 (이력 계산 전용)", "train_d1_4": "9/2~5 (학습)", "inner_d5": "9/6 (내부 검증)",
                      "val_test": "9/7~10 — 라벨 미사용, 거래 수만"},
         "rules": "학습 구간 지표의 '이전 거래'는 day 0 부터 거래 시각보다 엄격히 이전(같은 분 제외)."}

    # ---------- 0. 전체 소개 (라벨 포함, 데이터 소개용) ----------
    meta = json.load(open(os.path.join(P, "processed/HI-Small/meta.json"), encoding="utf-8"))
    allcols = pq.read_table(base_path, columns=["day", "is_laundering", "payment_format"]).to_pandas()
    R["overall"] = {
        "n_tx": int(len(allcols)), "n_accounts": int(meta.get("n_nodes", 0)), "n_pos": int(allcols.is_laundering.sum()),
        "pos_rate_pct": round(100 * allcols.is_laundering.mean(), 4),
        "ach_share_of_pos_pct": round(100 * (allcols.loc[allcols.is_laundering == 1, "payment_format"] == "ACH").mean(), 2),
        "daily_tx": {int(d): int(c) for d, c in allcols.day.value_counts().sort_index().items()},
        "note": "데이터 소개용(Test·꼬리 구간 포함 전체). 전처리 선정 근거로는 쓰지 않음",
    }
    del allcols

    # ---------- 1. day 0~5 적재 ----------
    cols = ["tx_id", "t", "day", "src", "dst", "amount_paid", "amount_received", "amount_paid_usd", "amount_received_usd",
            "payment_format", "payment_currency", "receiving_currency", "is_laundering", "from_bank_id", "to_bank_id"]
    df = pq.read_table(base_path, columns=cols, filters=[("day", "<=", 5)]).to_pandas()
    df["is_laundering"] = df["is_laundering"].astype("int64")  # int8 그대로면 100*pos 계산이 넘침
    for c in ["payment_format", "payment_currency", "receiving_currency"]:
        df[c] = df[c].astype("category")
    df["seg"] = np.select([df.day == 0, df.day.between(1, 4), df.day == 5], ["hist_d0", "train_d1_4", "inner_d5"], "x")
    grp = pd.read_parquet(os.path.join(P, "derived/HI-Small/tx_groups.parquet"), columns=["tx_id", "group_id", "pattern_type"])
    df = df.merge(grp, on="tx_id", how="left")
    print(f"loaded {len(df):,} rows in {time.time()-t0:.0f}s", flush=True)

    # ---------- 2. 불균형 ----------
    seg = df.groupby("seg").is_laundering.agg(n="size", pos="sum")
    seg["pos_rate_pct"] = 100 * seg.pos / seg.n
    seg["neg_per_pos"] = (seg.n - seg.pos) / seg.pos
    R["imbalance"] = json.loads(seg.round(4).to_json(orient="index"))
    daily = df.groupby("day").is_laundering.agg(n="size", pos="sum")
    daily.to_csv(os.path.join(a.out, "daily_counts_d0_5.csv"))

    tr = df[df.seg == "train_d1_4"].copy()
    pos = tr.is_laundering == 1

    # ---------- 3. 패턴 그룹 · 지급 방식 (전종문 집계와 대조) ----------
    R["train_positive_profile"] = {
        "n_pos": int(pos.sum()),
        "ach_pos": int((tr.payment_format[pos] == "ACH").sum()),
        "ach_share_pct": round(100 * (tr.payment_format[pos] == "ACH").mean(), 2),
        "with_official_pattern_group": int(tr.group_id[pos].notna().sum()),
        "with_group_pct": round(100 * tr.group_id[pos].notna().mean(), 2),
        "matching_rule": "tx_groups.parquet(공통 패키지): 공식 HI-Small_Patterns.txt 의 거래를 원본 행과 (시각·은행·계좌·금액·통화·지급방식) 전체 열로 대조해 tx_id 로 연결한 표. 미할당 = 라벨 1이지만 공식 패턴 목록에 없는 거래",
        "pattern_type_counts": {str(k): int(v) for k, v in tr.pattern_type[pos].value_counts(dropna=False).items()},
    }
    inn = df[df.seg == "inner_d5"]
    R["inner_positive_profile"] = {"n_pos": int(inn.is_laundering.sum()),
                                   "ach_share_pct": round(100 * (inn.payment_format[inn.is_laundering == 1] == "ACH").mean(), 2),
                                   "with_group_pct": round(100 * inn.group_id[inn.is_laundering == 1].notna().mean(), 2)}

    # ---------- 4. 금액 분포 ----------
    amt = tr.amount_paid_usd.to_numpy()
    qs = [0.5, 0.9, 0.99, 0.999]
    R["amount_usd_train"] = {
        "n_nonpositive": int((amt <= 0).sum()), "n_nan": int(np.isnan(amt).sum()),
        "quantiles": {str(q): float(np.quantile(amt, q)) for q in qs}, "max": float(amt.max()),
        "skew_raw": round(skew(amt), 2), "skew_log1p": round(skew(np.log1p(amt)), 3),
        "median_pos": float(np.median(amt[pos])), "median_neg": float(np.median(amt[~pos])),
        "max_over_p99": round(float(amt.max() / np.quantile(amt, 0.99)), 1),
    }
    cross = tr.payment_currency.astype(str) != tr.receiving_currency.astype(str)
    R["currency_train"] = {
        "cross_currency_share_pct": round(100 * cross.mean(), 3), "cross_currency_pos": int((cross & pos).sum()),
        "cross_currency_pos_rate_pct": round(100 * tr.is_laundering[cross].mean(), 4) if cross.any() else None,
        "n_currencies": int(tr.payment_currency.nunique()),
        "raw_amount_skew_ignoring_fx": round(skew(tr.amount_paid.to_numpy()), 1),
        "note": "원화 금액(amount_paid)은 통화 단위가 섞여 있어 그대로 합산·비교하면 안 됨. 공통 패키지는 USD 환산 열(amount_*_usd)을 제공",
    }
    rate_table(tr, "payment_format").round(4).to_csv(os.path.join(a.out, "train_payment_format.csv"))
    rate_table(tr, "payment_currency").round(4).to_csv(os.path.join(a.out, "train_payment_currency.csv"))
    R["payment_format_train"] = json.loads(rate_table(tr, "payment_format").round(4).to_json(orient="index"))

    # ---------- 5. 시간 ----------
    tr["hour"] = (tr.t % DAY_MIN) // 60
    hr = tr.groupby("hour").is_laundering.agg(n="size", pos="sum")
    hr["pos_rate_pct"] = 100 * hr.pos / hr.n
    hr.round(5).to_csv(os.path.join(a.out, "train_hour.csv"))
    R["hour_train"] = {"busiest_hour": int(hr.n.idxmax()), "max_pos_rate_hour": int(hr.pos_rate_pct.idxmax()),
                       "pos_rate_range_pct": [round(float(hr.pos_rate_pct.min()), 4), round(float(hr.pos_rate_pct.max()), 4)]}

    # ---------- 6. 계좌 이력 · 방향 · 반복 · 허브 · 분산/집중/연쇄 (학습 구간, 이전 거래만) ----------
    ev = df[df.day <= 4]  # 이력 = day 0~4 거래(학습 행의 시각보다 이전인 것만 셈)
    src_all, dst_all, t_all = ev.src.to_numpy(np.int64), ev.dst.to_numpy(np.int64), ev.t.to_numpy(np.float64)
    q_src, q_dst, q_t = tr.src.to_numpy(np.int64), tr.dst.to_numpy(np.int64), tr.t.to_numpy(np.float64)
    W = float(DAY_MIN)
    # 이전 송신·수신 횟수 (이력 전체 = 9/1 부터)
    acct = np.r_[src_all, dst_all]
    acct_t = np.r_[t_all, t_all]
    tr["src_prior_any"] = count_in_window(acct, acct_t, q_src, q_t, 1e9)
    tr["dst_prior_any"] = count_in_window(acct, acct_t, q_dst, q_t, 1e9)
    tr["src_prior_out"] = count_in_window(src_all, t_all, q_src, q_t, 1e9)
    tr["dst_prior_in"] = count_in_window(dst_all, t_all, q_dst, q_t, 1e9)
    # 24시간 창
    tr["src_out_24h"] = count_in_window(src_all, t_all, q_src, q_t, W)      # 분산(송신 빈도)
    tr["dst_in_24h"] = count_in_window(dst_all, t_all, q_dst, q_t, W)       # 집중(수신 빈도)
    tr["src_in_24h"] = count_in_window(dst_all, t_all, q_src, q_t, W)       # 받은 뒤 보냄(연쇄)
    tr["src_gap_prev_out_min"] = last_event_gap(src_all, t_all, q_src, q_t)
    tr["src_gap_prev_in_min"] = last_event_gap(dst_all, t_all, q_src, q_t)
    # 같은 계좌 쌍 반복
    pair_all = src_all * 1_000_003 + dst_all
    q_pair = q_src * 1_000_003 + q_dst
    tr["pair_prior"] = count_in_window(pair_all, t_all, q_pair, q_t, 1e9)
    tr["self_loop"] = tr.src == tr.dst
    print(f"history features done {time.time()-t0:.0f}s", flush=True)

    def cmp(col, f=np.median):
        return {"pos": float(f(tr.loc[pos, col].dropna())), "neg": float(f(tr.loc[~pos, col].dropna()))}

    hist_b = bucket(tr.src_prior_any, [-1, 0, 5, 50, 1000, 1e12], ["0(신규)", "1-5", "6-50", "51-1000", ">1000"])
    tr["src_hist_bucket"] = hist_b
    rate_table(tr, "src_hist_bucket").round(4).to_csv(os.path.join(a.out, "train_src_history_bucket.csv"))
    tr["pair_repeat"] = np.where(tr.pair_prior > 0, "반복 쌍", "첫 거래 쌍")
    tr["self_loop_s"] = np.where(tr.self_loop, "자기 계좌", "다른 계좌")
    tr["chain24"] = np.where(tr.src_in_24h > 0, "24h 내 수신 후 송신", "아님")
    R["history_train"] = {
        "src_new_share_pct": round(100 * (tr.src_prior_any == 0).mean(), 2),
        "dst_new_share_pct": round(100 * (tr.dst_prior_any == 0).mean(), 2),
        "src_hist_bucket": json.loads(rate_table(tr, "src_hist_bucket").round(4).to_json(orient="index", force_ascii=False)),
        "median_src_prior_any": cmp("src_prior_any"), "median_src_out_24h": cmp("src_out_24h"),
        "median_dst_in_24h": cmp("dst_in_24h"), "median_src_gap_prev_out_min": cmp("src_gap_prev_out_min"),
        "src_no_prior_out_share": {"pos": round(100 * tr.loc[pos, "src_gap_prev_out_min"].isna().mean(), 2),
                                   "neg": round(100 * tr.loc[~pos, "src_gap_prev_out_min"].isna().mean(), 2)},
    }
    R["repeat_pair_train"] = json.loads(rate_table(tr, "pair_repeat").round(4).to_json(orient="index", force_ascii=False))
    pair_counts = ev.groupby(["src", "dst"]).size()
    R["multi_edge_d0_4"] = {"n_pairs": int(len(pair_counts)), "pairs_with_2plus_tx_pct": round(100 * (pair_counts >= 2).mean(), 2),
                            "tx_on_repeated_pairs_pct": round(100 * pair_counts[pair_counts >= 2].sum() / pair_counts.sum(), 2),
                            "max_tx_one_pair": int(pair_counts.max())}
    R["self_loop_train"] = json.loads(rate_table(tr, "self_loop_s").round(4).to_json(orient="index", force_ascii=False))
    R["chain_train"] = json.loads(rate_table(tr, "chain24").round(4).to_json(orient="index", force_ascii=False))
    # 방향: 같은 계좌의 송신 수 vs 수신 수 비대칭
    out_deg = ev.groupby("src").size()
    in_deg = ev.groupby("dst").size()
    od, idg = out_deg.reindex(out_deg.index.union(in_deg.index), fill_value=0), in_deg.reindex(out_deg.index.union(in_deg.index), fill_value=0)
    R["direction_d0_4"] = {"accounts": int(len(od)), "only_send_pct": round(100 * ((od > 0) & (idg == 0)).mean(), 2),
                           "only_receive_pct": round(100 * ((od == 0) & (idg > 0)).mean(), 2),
                           "corr_out_in_log": round(float(np.corrcoef(np.log1p(od), np.log1p(idg))[0, 1]), 3)}
    # 허브
    tot = od + idg
    hubs = set(tot[tot >= HUB_MIN_TX].index)
    tr["src_hub"] = tr.src.isin(hubs)
    tr["dst_hub"] = tr.dst.isin(hubs)
    tr["hub_side"] = np.select([tr.src_hub & tr.dst_hub, tr.src_hub, tr.dst_hub], ["양쪽 허브", "송신 허브", "수신 허브"], "허브 아님")
    deg_sorted = np.sort(tot.to_numpy())[::-1]
    R["hub_d0_4"] = {"rule": f"day 0~4 송수신 합 {HUB_MIN_TX}건 이상", "n_hubs": len(hubs),
                     "hub_share_of_accounts_pct": round(100 * len(hubs) / len(tot), 4),
                     "top1pct_accounts_tx_share_pct": round(100 * deg_sorted[: max(1, len(deg_sorted) // 100)].sum() / deg_sorted.sum(), 2),
                     "max_degree": int(deg_sorted[0]), "median_degree": float(np.median(deg_sorted)),
                     "train_by_hub_side": json.loads(rate_table(tr, "hub_side").round(4).to_json(orient="index", force_ascii=False))}
    # 분산·집중 구간별 양성률
    tr["fanout_b"] = bucket(tr.src_out_24h, [-1, 0, 2, 10, 1e12], ["0", "1-2", "3-10", ">10"])
    tr["fanin_b"] = bucket(tr.dst_in_24h, [-1, 0, 2, 10, 1e12], ["0", "1-2", "3-10", ">10"])
    R["fan_out_24h_train"] = json.loads(rate_table(tr, "fanout_b").round(4).to_json(orient="index", force_ascii=False))
    R["fan_in_24h_train"] = json.loads(rate_table(tr, "fanin_b").round(4).to_json(orient="index", force_ascii=False))
    # 같은 분 거래(동시각) 비중 — 이력 특성의 '엄격히 이전' 처리 필요성
    same_min = tr.groupby(["src", "t"]).t.transform("size") > 1
    R["same_minute_train"] = {"src_same_minute_multi_tx_share_pct": round(100 * same_min.mean(), 2),
                              "pos_rate_in_same_minute_pct": round(100 * tr.is_laundering[same_min].mean(), 4)}
    # 같은 날 이전 거래 비중 — 전날 기준 그래프가 놓치는 정보의 크기
    first_today = df[df.day <= 4].groupby(["src", "day"]).t.transform("min")
    tr_first = first_today.loc[tr.index]
    R["same_day_prior_train"] = {
        "src_has_earlier_tx_same_day_pct": round(100 * (tr.t > tr_first).mean(), 2),
        "pos_with_same_day_prior_src_tx_pct": round(100 * (tr.t > tr_first)[pos].mean(), 2),
        "note": "전날까지의 그래프만 쓰면 이 비율의 거래에서 당일 앞선 송신 정보가 그래프 메시지에 빠짐(이력 특성이 당일 이전 거래를 쓰면 보완)"}

    # ---------- 7. 그림 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        ax[0].hist(amt[amt > 0], bins=200, color="#4C72B0"); ax[0].set_yscale("log"); ax[0].set_title(f"금액(USD) 원값, 왜도 {R['amount_usd_train']['skew_raw']}")
        ax[1].hist(np.log1p(amt[~pos]), bins=100, density=True, alpha=.6, label="정상", color="#4C72B0")
        ax[1].hist(np.log1p(amt[pos]), bins=100, density=True, alpha=.6, label="자금세탁", color="#DD8452")
        ax[1].set_title(f"log1p 변환 후, 왜도 {R['amount_usd_train']['skew_log1p']}"); ax[1].legend()
        fig.suptitle("학습 구간(9/2~5) 송금액 분포"); fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_amount_log.png"), dpi=120); plt.close(fig)

        pf = rate_table(tr, "payment_format")
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.bar(pf.index.astype(str), pf.pos_rate_pct, color="#DD8452"); ax.set_ylabel("양성률(%)")
        for i, (n, s) in enumerate(zip(pf.n, pf.share_of_pos_pct)):
            ax.text(i, pf.pos_rate_pct.iloc[i], f"양성 중 {s:.0f}%", ha="center", va="bottom", fontsize=8)
        ax.set_title("학습 구간 지급 방식별 양성률 · 양성 중 비중"); fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_payment_format.png"), dpi=120); plt.close(fig)

        hb = rate_table(tr, "src_hist_bucket").reindex(["0(신규)", "1-5", "6-50", "51-1000", ">1000"])
        fo = rate_table(tr, "fanout_b").reindex(["0", "1-2", "3-10", ">10"])
        fi = rate_table(tr, "fanin_b").reindex(["0", "1-2", "3-10", ">10"])
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
        ax[0].bar(hb.index.astype(str), hb.pos_rate_pct, color="#55A868"); ax[0].set_title("송신 계좌 이전 거래 수별 양성률(%)")
        ax[1].bar(fo.index.astype(str), fo.pos_rate_pct, color="#8172B2"); ax[1].set_title("송신 계좌 24h 내 송신 수(분산)별 양성률(%)")
        ax[2].bar(fi.index.astype(str), fi.pos_rate_pct, color="#C44E52"); ax[2].set_title("수신 계좌 24h 내 수신 수(집중)별 양성률(%)")
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_history_fan.png"), dpi=120); plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        x = np.arange(1, len(deg_sorted) + 1)
        ax.loglog(x, deg_sorted, color="#4C72B0"); ax.axhline(HUB_MIN_TX, ls="--", color="gray")
        ax.set_xlabel("계좌 순위"); ax.set_ylabel("송수신 거래 수(9/1~5)"); ax.set_title(f"계좌 연결 집중도 — 허브 {len(hubs)}개(≥{HUB_MIN_TX}건)")
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_degree.png"), dpi=120); plt.close(fig)
        R["figures"] = ["fig_amount_log.png", "fig_payment_format.png", "fig_history_fan.png", "fig_degree.png"]
    except Exception as e:  # 그림 실패해도 수치는 남김
        R["figures_error"] = repr(e)

    R["runtime_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(a.out, "eda_summary.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: R[k] for k in ["imbalance", "train_positive_profile", "amount_usd_train"]}, ensure_ascii=False, indent=1, default=str))
    print(f"done {R['runtime_sec']}s")


if __name__ == "__main__":
    main()
