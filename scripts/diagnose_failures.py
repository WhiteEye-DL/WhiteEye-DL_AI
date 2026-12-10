"""성능 원인 분석 (Train · Val 전용, Test 는 읽지 않음). 모델 선택용이 아니라 '왜 이런 결과가 나왔나' 확인용.

출력: outputs/runs/<data_version>/diagnosis.md · diagnosis.json
  A) 모든 모델이 놓친 양성의 공통 특징      B) ACH 가 아닌 양성의 탐지 실패
  C) MLP · LightGBM 격차(대조 실험 결과 포함)  D) 학습량 · 불균형 · 지급방식 분포 · 날짜 편향
  E) 그룹 가중치 전후                          F) 조기 종료 불안정성(같은 설정 재학습 후 반복별 곡선)
  G) 과거 양성 계좌와의 연결(이전 구간 라벨만 사용)
문서에는 '측정'(이 스크립트 출력)과 '해석 · 가설'을 나눠 적는다. 이 파일은 측정만 출력한다.

사용: python scripts/diagnose_failures.py            # F 포함(LightGBM 6회 재학습, CPU 약 10분)
      python scripts/diagnose_failures.py --skip-es  # F 제외
      python scripts/diagnose_failures.py --reuse-es # F 는 이전 결과 재사용
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from whiteeye.evaluate import UNGROUPED, EvalConfig, ap_auc, selected_mask  # noqa: E402
from whiteeye.utils import load_config, root_dir, save_json, work_dir  # noqa: E402

K = 500
ABLATION_TAGS = ("catmiss", "impute", "frac")       # 12/9 오전 원인 분석용 대조 실험(‘모든 모델’ 집합에서 제외)
BASE = [f"lgbm_relhist_n400_s{s}" for s in (42, 43, 44)]
GROUPW = [f"lgbm_relhist_groupw_n400_s{s}" for s in (42, 43, 44)]
MLP = ["mlp_relhist", "mlp_relhist_s43", "mlp_relhist_s44"]
# 12/9 새벽 보고의 '모든 모델이 놓친 양성 389건' 기준 집합(시드 42 의 서로 다른 설정 12개)
NIGHT12 = ["lgbm_basic", "mlp_basic", "lgbm_relhist", "lgbm_relhist_n400_s42", "lgbm_relhist_groupw_n400_s42",
           "mlp_relhist", "resmlp_relhist", "mlp_relhist_wbce", "mlp_relhist_focal", "mlp_relhist_posx5",
           "mlp_relhist_groupw", "mlp_relhist_label50"]
NUM_FEATS = ["log_amt_paid_usd", "amt_is_integer", "cross_currency", "same_bank", "hour", "src_is_new", "dst_is_new",
             "src_age", "dst_age", "src_out_cnt", "dst_in_cnt", "src_out_dt_last", "dst_in_dt_last", "pair_cnt",
             "pair_rev_cnt", "snap_src_out_deg", "snap_dst_in_deg", "snap_src_wcc_size", "src_out_cnt_1440m",
             "dst_in_cnt_1440m"]


def f(v, nd=3):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def day_rank(score, tie, day):
    """날짜 안에서의 순위(0 = 가장 위험). 동점은 tx_id 오름차순 — 평가기와 같은 규칙."""
    order = np.lexsort((tie, -score, day))
    rank = np.empty(len(score), np.int64)
    d_sorted = day[order]
    starts = np.r_[0, np.flatnonzero(np.diff(d_sorted)) + 1]
    pos = np.arange(len(order))
    first = np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    rank[order] = pos - first
    return rank


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-es", action="store_true")
    ap.add_argument("--reuse-es", action="store_true", help="이전 diagnosis.json 의 F 결과 재사용(재학습 생략)")
    a = ap.parse_args()
    dcfg, bcfg = load_config("data"), load_config("baselines")
    EvalConfig.from_yaml(load_config("eval"))  # 설정 파일 검증(Test 잠금 등)
    man = json.loads((work_dir(dcfg) / "data_manifest.json").read_text("utf-8"))
    root = root_dir("outputs", dcfg) / "runs" / man["data_version"]
    ev = pl.read_parquet(work_dir(dcfg) / "eval_val.parquet")
    et = pl.read_parquet(work_dir(dcfg) / "eval_train.parquet")
    y = ev["is_laundering"].to_numpy().astype(bool)
    tie, day = ev["tx_id"].to_numpy(), ev["day"].to_numpy()
    fmt = ev["payment_format"].to_numpy()

    runs = sorted(p.parent.name for p in root.glob("*/metrics.json"))
    base_runs = [r for r in runs if not any(t in r for t in ABLATION_TAGS)]
    scores = {r: pl.read_parquet(root / r / "pred_val.parquet")["score"].to_numpy() for r in runs}
    mets = {r: json.loads((root / r / "metrics.json").read_text("utf-8")) for r in runs}
    sel = {r: selected_mask(scores[r], tie, day, K, "daily") for r in runs}
    ref = {"LGBM(400회, 3시드 평균)": np.mean([scores[r] for r in BASE], 0),
           "MLP(3시드 평균)": np.mean([scores[r] for r in MLP], 0)}
    ranks = {n: day_rank(s, tie, day) for n, s in ref.items()}
    L = [f"# 성능 원인 분석 — 측정값 (Train · Val, {man['data_version']})", "",
         "> 자동 생성(scripts/diagnose_failures.py). Test 미사용. 해석 · 가설은 연구 문서에 따로 적는다.",
         f"> 기준: 일별 K={K}. A 의 '모든 모델' = 12/9 새벽 비교 12개 설정(시드 42). 시드 반복까지 넣은 {len(base_runs)}개 실행 기준 수는 A 첫 줄에 함께 적음.", ""]
    J = {}

    # ------------------------------------------------------------------ A. 모두 놓친 양성
    allmiss = y.copy()
    for r in NIGHT12:
        allmiss &= ~sel[r]
    caught = y & ~allmiss
    allmiss27 = y.copy()
    for r in base_runs:
        allmiss27 &= ~sel[r]
    neg_s = (~y) & ((tie.astype(np.int64) * 2654435761) % 20 == 0)     # 음성 5% 고정 표본
    gs = ev["group_size"].fill_null(0).to_numpy()
    pt = ev["pattern_type"].fill_null(UNGROUPED).to_numpy()
    fs_ = ev["first_seen_group"].fill_null(False).to_numpy()
    L += [f"## A. 모든 모델이 놓친 양성 {int(allmiss.sum())}건 vs 한 모델이라도 잡은 양성 {int(caught.sum())}건", "",
          f"- 시드 반복 포함 {len(base_runs)}개 실행 기준으로는 {int(allmiss27.sum())}건(그중 {int((allmiss27 & allmiss).sum())}건은 위 집합과 겹침). "
          "모델을 더할수록 '모두 놓침'은 줄어드는 지표라 집합을 고정해 비교한다.", ""]

    def share_table(col, name):
        vals = sorted(set(col[y].tolist()), key=lambda v: -int(((col == v) & y).sum()))
        rows = []
        for v in vals:
            m_ = int(((col == v) & allmiss).sum()); c_ = int(((col == v) & caught).sum())
            rows.append([v, m_, f"{m_ / allmiss.sum():.1%}", c_, f"{c_ / caught.sum():.1%}", f"{m_ / max(m_ + c_, 1):.1%}"])
        return md_table([name, "놓침", "놓침 비율", "잡음", "잡음 비율", "이 값의 미탐률"], rows)

    L += ["### A-1. 지급방식", ""] + share_table(fmt, "지급방식")
    L += ["", "### A-2. 패턴 유형 (그룹 없음 = UNGROUPED)", ""] + share_table(pt, "패턴")
    gbin = np.where(gs == 0, "그룹없음", np.where(gs <= 5, "2~5", np.where(gs <= 10, "6~10", np.where(gs <= 20, "11~20", "21+"))))
    L += ["", "### A-3. 그룹 크기", ""] + share_table(gbin, "크기")
    fsl = np.where(gs == 0, "그룹없음", np.where(fs_, "처음 보는 그룹", "Train 에 있던 그룹"))
    L += ["", "### A-4. 처음 보는 그룹 여부", ""] + share_table(fsl, "구분")
    L += ["", "### A-5. 날짜", ""] + share_table(day.astype(str), "day")

    # 특성 분포 (Val 특성 행렬)
    from whiteeye.features.loader import all_feature_columns, load_matrix
    from whiteeye.utils import env_dir
    env = env_dir(bcfg["common"]["env"], dcfg)
    cols = all_feature_columns(env)
    Xv, mv = load_matrix(env, ["val"], cols)
    assert np.array_equal(mv["tx_id"], tie)
    ci = {c: cols.index(c) for c in cols}
    rows, jfe = [], {}
    for c in NUM_FEATS:
        x = Xv[:, ci[c]]
        def st(mask):
            v = x[mask]
            na = float(np.isnan(v).mean())
            vv = v[~np.isnan(v)]
            return (float(np.median(vv)) if len(vv) else None), na
        (m1, n1), (m2, n2), (m3, n3) = st(allmiss), st(caught), st(neg_s)
        rows.append([c, f(m1), f(m2), f(m3), f"{n1:.0%}/{n2:.0%}/{n3:.0%}"])
        jfe[c] = {"missed_median": m1, "caught_median": m2, "neg_median": m3, "na": [n1, n2, n3]}
    L += ["", "### A-6. 특성 중앙값 (놓침 / 잡음 / 음성 5% 표본)", ""]
    L += md_table(["특성", "놓친 양성", "잡은 양성", "음성", "결측률 놓침/잡음/음성"], rows)
    for n, rk in ranks.items():
        r_ = rk[allmiss]
        q = np.percentile(r_, [10, 25, 50, 75]).astype(int).tolist()
        L += ["", f"- {n} 기준 놓친 양성의 하루 안 순위: 10%={q[0]:,} · 25%={q[1]:,} · 중앙={q[2]:,} · 75%={q[3]:,} "
                  f"(하루 거래 약 48만 건) · 상위 1,000 안 {np.mean(r_ < 1000):.1%} · 5,000 안 {np.mean(r_ < 5000):.1%} · "
                  f"5만 안 {np.mean(r_ < 50000):.1%}"]
    J["A"] = {"n_missed": int(allmiss.sum()), "n_caught": int(caught.sum()), "features": jfe, "set": NIGHT12,
              "n_missed_all_runs": int(allmiss27.sum()), "all_runs": base_runs}

    # ------------------------------------------------------------------ B. ACH 가 아닌 양성
    L += ["", "## B. 지급방식별 탐지 (ACH 아닌 양성)", ""]
    trd = et.filter(pl.col("day") <= 3)
    tr_tab = (et.group_by("payment_format").agg(pl.len().alias("n"), pl.col("is_laundering").sum().alias("pos"))
              .join(trd.group_by("payment_format").agg(pl.col("is_laundering").sum().alias("pos_d03")), on="payment_format", how="left"))
    va_tab = ev.group_by("payment_format").agg(pl.len().alias("n_val"), pl.col("is_laundering").sum().alias("pos_val"))
    tab = tr_tab.join(va_tab, on="payment_format", how="full", coalesce=True).fill_null(0).sort("pos", descending=True)
    rows = [[r["payment_format"], r["pos"], r["pos_d03"], f"{r['pos'] / max(r['n'], 1) * 1e4:.1f}", r["pos_val"],
             f"{r['pos_val'] / max(r['n_val'], 1) * 1e4:.1f}"] for r in tab.iter_rows(named=True)]
    L += md_table(["지급방식", "Train 양성(0~5일)", "실제 학습 양성(0~3일)", "Train 양성/1만", "Val 양성", "Val 양성/1만"], rows)
    jb = {}
    for n, s in ref.items():
        rk = ranks[n]
        selm = rk < K
        rows = []
        for v in ["ACH", "Cheque", "Credit Card", "Cash", "Bitcoin"]:
            mk = fmt == v
            pos = int((mk & y).sum())
            aa = ap_auc(y[mk], s[mk])
            rows.append([v, pos, f"{(selm & mk & y).sum() / max(pos, 1):.3f}", f"{int(np.median(rk[mk & y])):,}",
                         f(aa["roc_auc"]), f(aa["average_precision"]), f"{(selm & mk).sum() / selm.sum():.1%}"])
            jb.setdefault(n, {})[v] = {"pos": pos, "recall": float((selm & mk & y).sum() / max(pos, 1)),
                                       "median_rank": int(np.median(rk[mk & y])), **aa}
        L += ["", f"### {n}", ""]
        L += md_table(["지급방식", "Val 양성", f"R@{K}/일", "양성 하루 순위 중앙", "방식 안 AUC", "방식 안 AP",
                       f"상위 {K} 중 이 방식 비율"], rows)
        nonach = (fmt != "ACH") & y
        for kk in (1000, 5000, 20000):
            L.append(f"- 하루 K={kk:,} 이면 ACH 아닌 양성 재현율 {np.mean(rk[nonach] < kk):.3f}")
        # 가정 실험(정책 아님): ACH 아닌 거래만 따로 같은 점수로 줄 세워 하루 Q건을 뽑으면?
        na_mask = fmt != "ACH"
        rk_na = np.full(len(s), np.iinfo(np.int64).max)
        rk_na[na_mask] = day_rank(s[na_mask], tie[na_mask], day[na_mask])
        for q in (25, 50, 100):
            hit = int(((rk_na < q) & y).sum())
            L.append(f"- (가정) ACH 아닌 거래 안에서만 하루 {q}건을 따로 뽑으면: 양성 {hit}건 / {q * 2}건 "
                     f"(재현율 {hit / max(nonach.sum(), 1):.3f}, 정밀도 {hit / (q * 2):.3f})")
    J["B"] = jb

    # ------------------------------------------------------------------ C. MLP vs LGBM
    L += ["", "## C. MLP · LightGBM 격차", ""]
    def summ(names):
        names = [n for n in names if n in mets]
        if not names:
            return None
        aps = [mets[n]["average_precision"] for n in names]
        rs = [mets[n]["at_k"][str(K)]["daily"]["recall"] for n in names]
        return len(names), float(np.mean(aps)), float(min(aps)), float(max(aps)), float(np.mean(rs))

    groups = {
        "LGBM relhist 400회": BASE,
        "LGBM relhist 400회 + MLP 와 같은 전처리(결측 중앙값)": [f"lgbm_relhist_n400_impute_s{s}" for s in (42, 43, 44)],
        "MLP relhist (기본 전처리)": MLP,
        "MLP relhist + 범주 one-hot + 결측 표시": [f"mlp_relhist_catmiss_s{s}" for s in (42, 43, 44)],
        "LGBM 학습량 25%": ["lgbm_relhist_n400_frac25"], "LGBM 학습량 50%": ["lgbm_relhist_n400_frac50"],
        "MLP 학습량 25%": ["mlp_relhist_frac25"], "MLP 학습량 50%": ["mlp_relhist_frac50"],
    }
    rows, jc = [], {}
    for g, names in groups.items():
        s_ = summ(names)
        if s_:
            rows.append([g, s_[0], f"{s_[1]:.3f} ({s_[2]:.3f}~{s_[3]:.3f})", f"{s_[4]:.3f}"])
            jc[g] = s_
    L += md_table(["설정", "실행 수", "Val AP 평균 (최소~최대)", f"R@{K}/일 평균"], rows)
    hist_rows = []
    for n in MLP + [f"mlp_relhist_catmiss_s{s}" for s in (42, 43, 44)]:
        if n in mets and "history" in mets[n].get("extra", {}):
            h = mets[n]["extra"]["history"]
            b = max(h, key=lambda r: r["holdout_ap"])
            hist_rows.append([n, len(h), b["epoch"], f"{b['holdout_ap']:.3f}", f"{mets[n]['average_precision']:.3f}",
                              " → ".join(f"{r['holdout_ap']:.2f}" for r in h)])
    L += ["", "### C-1. MLP 에폭별 홀드아웃 AP (조기 종료 근거)", ""]
    L += md_table(["실험", "에폭 수", "최고 에폭", "홀드아웃 AP(최고)", "Val AP", "에폭별 홀드아웃 AP"], hist_rows)
    J["C"] = jc

    # ------------------------------------------------------------------ D. 분포 · 편향
    L += ["", "## D. 학습량 · 불균형 · 분포", ""]
    allf = pl.concat([et.select("day", "is_laundering", "payment_format", "pattern_type"),
                      ev.select("day", "is_laundering", "payment_format", "pattern_type")])
    dd = (allf.group_by("day").agg(pl.len().alias("n"), pl.col("is_laundering").sum().alias("pos"),
                                   ((pl.col("payment_format") == "ACH") & (pl.col("is_laundering") == 1)).sum().alias("pos_ach"))
          .sort("day"))
    seg = lambda d: "학습(0~3)" if d <= 3 else ("홀드아웃(4~5)" if d <= 5 else "Val(6~7)")  # noqa: E731
    rows = [[r["day"], seg(r["day"]), f"{r['n']:,}", r["pos"], f"{r['pos'] / r['n'] * 1e4:.1f}", f"{r['pos_ach'] / max(r['pos'], 1):.0%}"]
            for r in dd.iter_rows(named=True)]
    L += md_table(["day", "구간", "거래", "양성", "양성/1만", "양성 중 ACH"], rows)
    seg_e = allf.with_columns(pl.col("day").map_elements(seg, return_dtype=pl.String).alias("seg"),
                              pl.col("pattern_type").fill_null(UNGROUPED))
    pt_tab = (seg_e.filter(pl.col("is_laundering") == 1).group_by("seg", "pattern_type").len()
              .pivot(on="seg", index="pattern_type", values="len").fill_null(0))
    segs = ["학습(0~3)", "홀드아웃(4~5)", "Val(6~7)"]
    tot = {s: max(int(pt_tab[s].sum()), 1) for s in segs if s in pt_tab.columns}
    rows = [[r["pattern_type"]] + [f"{r.get(s, 0)} ({r.get(s, 0) / tot[s]:.0%})" for s in segs if s in tot]
            for r in pt_tab.sort(segs[0], descending=True).iter_rows(named=True)]
    L += ["", "### D-1. 구간별 양성 패턴 구성", ""] + md_table(["패턴"] + [s for s in segs if s in tot], rows)
    sp = mets[BASE[0]]["meta"]["split"] if "meta" in mets[BASE[0]] else json.loads((root / BASE[0] / "config.json").read_text("utf-8"))["split"]
    L += ["", f"- 실제 학습 표본: {sp['n_train']:,}행(양성 {sp['pos_train']:,}, 음성 0.2 비율로 줄임) · "
              f"홀드아웃 {sp['n_holdout']:,}행(양성 {sp['pos_holdout']:,}) · Val {sp['n_val']:,}행(양성 {sp['pos_val']:,})"]
    J["D"] = {"by_day": dd.to_dicts()}

    # ------------------------------------------------------------------ E. 그룹 가중치 전후
    L += ["", "## E. 그룹 크기 가중치 전후 (LightGBM 400회, 시드 3개 평균)", ""]

    def gm(names):
        out = {"AP": [], "R": [], "disc": [], "first": [], "ungr": [], "bins": {}, "types": {}}
        for n in names:
            m = mets[n]; g = m["groups"]
            out["AP"].append(m["average_precision"]); out["R"].append(m["at_k"][str(K)]["daily"]["recall"])
            out["disc"].append(g["group_discovery_rate"]); out["first"].append(g["first_seen_groups"]["rate"])
            out["ungr"].append(g["ungrouped_positives"]["recall"])
            for b in g["discovery_by_size_bin"]:
                out["bins"].setdefault(b["size_bin"], []).append((b["found"], b["groups"]))
            for t in g["recall_by_pattern_type"]:
                out["types"].setdefault(t["pattern_type"], []).append((t["hits"], t["pos"]))
        return out

    b0, b1 = gm(BASE), gm(GROUPW)
    m_ = lambda v: f"{np.mean(v):.3f}"  # noqa: E731
    L += md_table(["지표", "가중치 없음", "그룹 크기 가중"],
                  [["AP", m_(b0["AP"]), m_(b1["AP"])], [f"거래 R@{K}/일", m_(b0["R"]), m_(b1["R"])],
                   ["그룹 발견율", m_(b0["disc"]), m_(b1["disc"])], ["처음 보는 그룹 발견율", m_(b0["first"]), m_(b1["first"])],
                   ["그룹 없는 양성 재현율", m_(b0["ungr"]), m_(b1["ungr"])]])
    rows = []
    for b in sorted(b0["bins"]):
        f0 = np.mean([x for x, _ in b0["bins"][b]]); f1 = np.mean([x for x, _ in b1["bins"].get(b, [(0, 0)])])
        rows.append([b, b0["bins"][b][0][1], f"{f0:.1f}", f"{f1:.1f}"])
    L += ["", "### E-1. 그룹 크기 구간별 발견 그룹 수(평균)", ""] + md_table(["크기", "Val 그룹 수", "가중치 없음", "그룹 크기 가중"], rows)
    rows = []
    for t in sorted(b0["types"]):
        h0 = np.mean([x for x, _ in b0["types"][t]]); h1 = np.mean([x for x, _ in b1["types"].get(t, [(0, 0)])])
        rows.append([t, b0["types"][t][0][1], f"{h0:.1f}", f"{h1:.1f}"])
    L += ["", "### E-2. 패턴 유형별 잡은 양성 거래 수(평균)", ""] + md_table(["패턴", "Val 양성", "가중치 없음", "그룹 크기 가중"], rows)
    J["E"] = {"base": {k: v for k, v in b0.items() if k in ("AP", "R", "disc", "first", "ungr")},
              "groupw": {k: v for k, v in b1.items() if k in ("AP", "R", "disc", "first", "ungr")}}

    # ------------------------------------------------------------------ G. 과거 양성 계좌와의 연결
    L += ["", "## G. 과거에 양성 거래에 등장한 계좌와의 연결 (라벨은 예측 시점 이전 구간만 사용)", "",
          "> '연결' = 거래의 보내는 · 받는 계좌 중 하나가 이전 구간의 양성 거래에 등장. 홀드아웃 행은 Val 에만 맞춘 결과인지 확인용.", ""]
    jg = {}
    rows = []
    for name, lab, tgt in (("라벨 0~3일 → 홀드아웃 4~5일", et.filter(pl.col("day") <= 3), et.filter(pl.col("day") >= 4)),
                           ("라벨 0~5일 → Val 6~7일", et, ev)):
        p_ = lab.filter(pl.col("is_laundering") == 1)
        bad = np.array(sorted(set(p_["src"].to_list()) | set(p_["dst"].to_list())))
        yy = tgt["is_laundering"].to_numpy().astype(bool)
        ff = tgt["payment_format"].to_numpy()
        lk = np.isin(tgt["src"].to_numpy(), bad) | np.isin(tgt["dst"].to_numpy(), bad)
        for nm, m in (("전체", np.ones(len(yy), bool)), ("ACH", ff == "ACH"), ("ACH 아님", ff != "ACH")):
            a_, b_ = m & lk, m & ~lk
            rows.append([name, nm, f"{a_.sum():,}", int((a_ & yy).sum()), f"{(a_ & yy).sum() / max(a_.sum(), 1) * 1e4:.1f}",
                         f"{b_.sum():,}", int((b_ & yy).sum()), f"{(b_ & yy).sum() / max(b_.sum(), 1) * 1e4:.1f}",
                         f"{(a_ & yy).sum() / max((m & yy).sum(), 1):.0%}"])
            jg[f"{name}|{nm}"] = {"linked_n": int(a_.sum()), "linked_pos": int((a_ & yy).sum()),
                                  "unlinked_n": int(b_.sum()), "unlinked_pos": int((b_ & yy).sum())}
    L += md_table(["구간", "지급방식", "연결 거래", "연결 양성", "연결 양성/1만", "비연결 거래", "비연결 양성", "비연결 양성/1만",
                   "양성 중 연결 비율"], rows)
    p_ = et.filter(pl.col("is_laundering") == 1)
    bad = np.array(sorted(set(p_["src"].to_list()) | set(p_["dst"].to_list())))
    lk = np.isin(ev["src"].to_numpy(), bad) | np.isin(ev["dst"].to_numpy(), bad)
    selr = ranks["LGBM(400회, 3시드 평균)"] < K
    rows = []
    for nm, m in (("ACH · 연결", (fmt == "ACH") & lk), ("ACH · 비연결", (fmt == "ACH") & ~lk), ("ACH 아님 · 연결", (fmt != "ACH") & lk),
                  ("ACH 아님 · 비연결", (fmt != "ACH") & ~lk)):
        rows.append([nm, int((m & y).sum()), int((m & y & selr).sum()), int((m & selr).sum()),
                     int((m & y & allmiss).sum())])
    L += ["", f"### G-1. LGBM(400회, 3시드 평균) 일별 상위 {K} 과의 관계 (Val)", ""]
    L += md_table(["구간", "Val 양성", f"상위 {K} 에서 잡음", f"상위 {K} 중 이 구간 거래 수", "모두 놓친 양성(A)"], rows)
    J["G"] = jg

    # ------------------------------------------------------------------ F. 조기 종료
    grid = [10, 20, 30, 50, 75, 100, 150, 200, 300, 400]
    jf = None
    if a.reuse_es and (root / "diagnosis.json").exists():
        jf = json.loads((root / "diagnosis.json").read_text("utf-8")).get("F")
    if jf is None and not a.skip_es:
        from run_baseline import Data
        from whiteeye.baselines.losses import group_size_weights
        from whiteeye.baselines.models import train_lgbm
        D = Data(dcfg, bcfg)
        Xtr, Xho, Xva, cols_ = D.view("relhist")
        jf = {}
        for tag, wfn in (("가중치 없음", None), ("그룹 크기 가중", "g")):
            for sd in (42, 43, 44):
                w = group_size_weights(D.ytr, D.gsize_tr, 1.0, "unit") if wfn else None
                params = {**bcfg["lgbm"], "early_stopping_rounds": 100000}
                m = train_lgbm(Xtr, D.ytr, Xho, D.yho, params, sd, weight=w, feature_names=cols_, log=lambda s: None)
                ho = np.asarray(m.evals_result_["valid_0"]["average_precision"])
                best, stop = 0, None
                for i in range(len(ho)):                     # early_stopping(50) 이 멈췄을 지점 재현
                    if ho[i] > ho[best]:
                        best = i
                    if i - best >= bcfg["lgbm"]["early_stopping_rounds"]:
                        stop = i
                        break
                va = {g: ap_auc(y, m.predict(Xva, raw_score=True, num_iteration=g))["average_precision"] for g in grid}
                jf[f"{tag}_s{sd}"] = {"es_best_iter": best + 1, "es_stop_at": stop, "holdout_ap": ho.tolist(), "val_ap_grid": va}
    if jf:
        L += ["", "## F. 조기 종료 불안정성 (같은 설정을 400회 끝까지 학습 후 반복별 AP)", "",
              "> 홀드아웃 = Train 4~5일(음성 0.2 비율). Val 곡선은 원인 확인용으로만 계산 — 반복 수 선택에 쓰지 않는다.", ""]
        rows = []
        for k_, v in jf.items():
            tag, sd = k_.rsplit("_s", 1)
            ho, va = v["holdout_ap"], {int(g): x for g, x in v["val_ap_grid"].items()}
            b = v["es_best_iter"]
            rows.append([tag, sd, b, f"{ho[b - 1]:.3f}", f"{ho[-1]:.3f}"] + [f"{va[g]:.3f}" for g in grid])
        L += md_table(["가중치", "시드", "조기종료 선택 반복", "홀드아웃 AP(선택)", "홀드아웃 AP(400)"] + [f"Val AP@{g}" for g in grid], rows)
        hd = [["실행"] + [str(g) for g in grid]]
        for k_, v in jf.items():
            hd.append([k_] + [f"{v['holdout_ap'][g - 1]:.3f}" for g in grid])
        L += ["", "### F-1. 반복별 홀드아웃 AP", ""] + md_table(hd[0], hd[1:])
        J["F"] = jf

    (root / "diagnosis.md").write_text("\n".join(L) + "\n", "utf-8")
    save_json(J, root / "diagnosis.json")
    print("\n".join(L))


if __name__ == "__main__":
    main()
