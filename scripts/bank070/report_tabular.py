"""eval_tabular.py 표로 그림(PNG, Malgun Gothic)과 오류 분석 표를 만든다. 지표를 새로 계산하지 않는다(순위 · 포함 여부만).

사용: PYTHONPATH=src python scripts/bank070/report_tabular.py --tables <표 폴더> --figs <그림 폴더> --csv <원본>
      --bank 070 <A 폴더> <실행 폴더> --bank 012 <A 폴더> <실행 폴더>   (표 이름 앞머리 = '<은행>_')
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye import bank_view as bv  # noqa: E402
from whiteeye.baselines import bank070 as T  # noqa: E402
from whiteeye.evaluate import selected_mask  # noqa: E402

BLUE, ORANGE, AQUA, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "figure.facecolor": "white", "legend.frameon": False})
KO = {"B01-amount": "금액 내림차순", "B02-format": "지급 방식 양성률만", "B03-hour": "시간대 양성률만", "B04-srcfreq": "송신 계좌 24시간 건수", "B05-dstfreq": "수취 계좌 과거 수신 건수",
      "B06-fmtamt": "지급 방식×금액 표", "B07-logreg": "로지스틱 회귀", "C09-acctlookup": "계좌 조회표(기억)", "T01-basic": "LightGBM 거래 정보만", "T02-hist": "LightGBM +이력",
      "T03-rel": "LightGBM +이력+관계", "T03-repostop": "T03, 저장소 조기 종료", "T04-spw": "T03, 양성 가중", "T05-neg20": "T03, 음성 20% 표본", "C01-noformat": "T03에서 지급 방식 뺌",
      "C02-notime": "T03에서 시간·요일 뺌", "C03-nocum": "T03에서 누적 값 뺌", "C04-notimecum": "T03에서 시간·누적 뺌", "C05-nosrc": "T03에서 송신 계좌 정보 뺌", "C06-noformatsrc": "T03에서 지급 방식·송신 뺌",
      "C07-id": "T03 + 계좌 ID(기억 측정)", "C11-nodst": "T03에서 수취 계좌 정보 뺌", "C12-nosrcdst": "T03에서 송신·수취 정보 뺌", "C13-day4only": "T03, 9/5만 학습", "E7-b1": "T03 + B1",
      "E7-b1shuf": "T03 + 섞은 B1"}
MAIN = ["T01-basic", "T02-hist", "T03-rel"]


def fig_ap(t, banks, figs):
    f, ax = plt.subplots(1, len(banks), figsize=(6.2 * len(banks), 8), sharey=True, squeeze=False)
    for a, b in zip(ax[0], banks):
        s, info = pl.read_csv(t / f"{b}_summary.csv"), json.loads((t / f"{b}_eval_info.json").read_text("utf-8"))
        d = {r["exp_id"]: r for r in s.iter_rows(named=True)}
        order = [e for e in KO if e in d][::-1]
        r = info["random"]
        a.axvspan(r["ap_lo"], r["ap_hi"], color=GRAY, alpha=.25, lw=0)
        a.axvline(r["ap"], color=INK2, lw=1.5, ls=(0, (6, 4)))
        for i, e in enumerate(order):
            c = BLUE if e in MAIN else GRAY
            a.plot([d[e]["ap_min"], d[e]["ap_max"]], [i, i], color=c, lw=2, solid_capstyle="round")
            a.plot(d[e]["ap_mean"], i, "o", ms=8, color=c, mec="white", mew=1.5)
        a.set_yticks(range(len(order)), [KO[e] for e in order])
        a.set_xscale("log")
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if d["T03-rel"]["ap_mean"] < .01:
            a.set_xticks([.001, .002, .005, .01])
        a.set_title(f"은행 {b} (양성 {info['pos']} / 후보 {info['n']:,})\n점선 무작위 {r['ap']:.4f}, 회색 띠 무작위 95%", loc="left", fontsize=11)
        a.set_xlabel("평가 9/7~8 AP (로그 눈금). 점 = 시드 평균, 선 = 시드 최소~최대")
        a.grid(axis="y", visible=False)
    f.suptitle("같은 코드로 돌린 결과: 070은 무작위 수준, 012는 무작위를 크게 넘음", x=.01, ha="left", fontsize=13)
    f.tight_layout()
    f.savefig(figs / "fig_c1_ap_dot.png", dpi=150)
    plt.close(f)


def fig_curve(t, banks, figs):
    f, ax = plt.subplots(1, len(banks), figsize=(5.8 * len(banks), 4.3), squeeze=False)
    for a, b in zip(ax[0], banks):
        c = pl.read_csv(t / f"{b}_curves.csv")
        for e, col in [("T01-basic", BLUE), ("T02-hist", ORANGE), ("T03-rel", AQUA)]:
            g = c.filter(pl.col("exp_id") == e)
            a.plot(g["k_per_day"], g["recall"] * 100, "-o", color=col, lw=2, ms=7, mec="white", mew=1.5, label=KO[e])
        g = c.filter(pl.col("exp_id") == "T03-rel")
        pos = json.loads((t / f"{b}_eval_info.json").read_text("utf-8"))["pos"]
        a.plot(g["k_per_day"], g["random_hits"] / pos * 100, color=INK2, lw=1.5, ls=(0, (6, 4)), label="무작위 기댓값")
        info = json.loads((t / f"{b}_eval_info.json").read_text("utf-8"))
        ks = g["k_per_day"].to_list()
        band = []
        for k in ks:
            q = np.cumsum(T.random_hits_dist([tuple(x) for x in info["daily"]], k))
            band.append((np.searchsorted(q, .025) / pos * 100, np.searchsorted(q, .975) / pos * 100))
        a.fill_between(ks, *zip(*band), color=GRAY, alpha=.25, lw=0, label="무작위 95% 범위")
        a.set_title(f"은행 {b}", loc="left", fontsize=11)
        a.set_xlabel("하루 조사 건수 K")
        a.set_ylabel("Recall@K (%)")
        a.set_ylim(0)
        a.legend(fontsize=9)
    f.suptitle("조사량별 재현율 (평가 9/7~8, 시드 평균). 두 칸의 세로 눈금이 다름", x=.01, ha="left", fontsize=12)
    f.tight_layout()
    f.savefig(figs / "fig_c2_recall_curve.png", dpi=150)
    plt.close(f)


def fig_perm(t, banks, figs):
    f, ax = plt.subplots(1, len(banks), figsize=(5.8 * len(banks), 3.6), squeeze=False)
    for a, b in zip(ax[0], banks):
        r = pl.read_csv(t / f"{b}_metrics_runs.csv")
        x, o = r.filter(pl.col("exp_id") == "C08-perm")["ap"].to_numpy(), r.filter(pl.col("run_id") == "T03-rel_s42")["ap"][0]
        a.plot(x, np.linspace(.2, .8, len(x)), "o", ms=8, color=GRAY, mec="white", mew=1.5, label=f"라벨을 섞은 모델 {len(x)}개")
        a.axvline(o, color=BLUE, lw=2, label=f"실제 라벨 모델 AP {o:.4f}")
        a.set_ylim(0, 1.35)
        a.set_yticks([])
        a.set_title(f"은행 {b}", loc="left", fontsize=11)
        a.set_xlabel("평가 9/7~8 AP (T03, 시드 42)")
        if o > 10 * x.max():
            a.set_xscale("log")
            a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5)) if a.get_xscale() == "linear" else None
        a.legend(fontsize=9, loc="upper left" if o < 10 * x.max() else "upper center")
    f.suptitle("라벨을 날짜 안에서 섞어 다시 학습한 결과와 비교", x=.01, ha="left", fontsize=12)
    f.tight_layout()
    f.savefig(figs / "fig_c3_permutation.png", dpi=150)
    plt.close(f)


def fig_power(t, figs):
    p, i = pl.read_csv(t / "070_power.csv"), json.loads((t / "070_eval_info.json").read_text("utf-8"))
    f, a = plt.subplots(figsize=(6.2, 4))
    a.plot(p["mean_ap"], p["power_ap"] * 100, "-o", color=BLUE, lw=2, ms=7, mec="white", mew=1.5, label="AP 검정")
    a.plot(p["mean_ap"], p["power_hits500"] * 100, "-o", color=ORANGE, lw=2, ms=7, mec="white", mew=1.5, label="상위 500 적중 검정")
    a.axhline(80, color=INK2, lw=1.5, ls=(0, (6, 4)))
    a.text(p["mean_ap"][-2], 76, "80%", color=INK2, va="top")
    a.set_xlim(0.001, float(p["mean_ap"][-2]) * 1.05)
    a.set_xlabel(f"가상 모델의 평균 AP (무작위 {i['random']['ap']:.4f})")
    a.set_ylabel("무작위와 구분할 확률 (%)")
    a.set_title("070: 어느 정도 신호면 잡아냈을까 (양성 133건, 단측 5%)", loc="left", fontsize=11)
    a.legend(loc="lower right")
    f.tight_layout()
    f.savefig(figs / "fig_c4_power.png", dpi=150)
    plt.close(f)


def fig_b1(t, banks, figs):
    f, ax = plt.subplots(1, len(banks), figsize=(5.8 * len(banks), 2.9), squeeze=False)
    for a, b in zip(ax[0], banks):
        d = pl.read_csv(t / f"{b}_diffs.csv")
        rows = [("E7-b1", "T03-rel", "A+B1 대 A"), ("E7-b1shuf", "T03-rel", "A+섞은 B1 대 A"), ("E7-b1", "E7-b1shuf", "A+B1 대 A+섞은 B1")][::-1]
        for k, (m, v, _) in enumerate(rows):
            r = d.filter((pl.col("model") == m) & (pl.col("versus") == v)).row(0, named=True)
            a.plot([r["ap_diff_lo"], r["ap_diff_hi"]], [k, k], color=BLUE if m == "E7-b1" else GRAY, lw=2)
            a.plot(r["ap_diff"], k, "o", ms=8, color=BLUE if m == "E7-b1" else GRAY, mec="white", mew=1.5)
        a.axvline(0, color=INK2, lw=1.5, ls=(0, (6, 4)))
        a.set_yticks(range(3), [r[2] for r in rows])
        a.set_ylim(-.6, 2.6)
        a.set_title(f"은행 {b}", loc="left", fontsize=11)
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        a.set_xlabel("AP 차이 (시드 3개 평균, 95% 부트스트랩 구간)")
        a.grid(axis="y", visible=False)
    f.suptitle("B1(수취 계좌의 24시간 전 은행 고유 송신 계좌 수)을 더한 효과. 두 칸의 가로 눈금이 다름", x=.01, ha="left", fontsize=12)
    f.tight_layout()
    f.savefig(figs / "fig_c5_b1.png", dpi=150)
    plt.close(f)


def errors(t, bank, data, runs, csv):
    """평가 양성이 어느 모델에서 상위 500에 들었는지, 놓친 양성의 속성."""
    raw = bv.bank_candidates(bv.read_raw_bank_columns(csv), bank, (6, 7))
    e = pl.read_parquet(data / "edges.parquet").with_columns(pl.col("tx_id").cast(pl.Int64)).drop("day")
    voc = json.loads((data / "feature_groups.json").read_text("utf-8"))["category_vocab"]["payment_format"]
    x = raw.join(e, on="tx_id", how="left", maintain_order="left").with_columns(
        pl.col("payment_format_code").replace_strict(dict(enumerate(voc)), default="미지").alias("fmt"))
    y, day, tx = x["is_laundering"].to_numpy() == 1, x["day"].to_numpy(), x["tx_id"].to_numpy()
    q = np.quantile(x["log_amt_paid_usd"].to_numpy(), [.25, .5, .75])
    x = x.with_columns(pl.Series("금액 구간", np.array(["1(작음)", "2", "3", "4(큼)"])[np.searchsorted(q, x["log_amt_paid_usd"].to_numpy(), side="right")]),
                       (pl.col("t") % 1440 // 360).cast(pl.String).alias("6시간대"), pl.col("day").cast(pl.String).alias("날짜(day)"),
                       pl.col("fmt").alias("지급 방식"), pl.col("src").cast(pl.String).alias("송신 계좌 번호"))
    tab, hit = [], {}
    for r in sorted(runs.glob("T0[1-5]-*_s*")):
        s = x.select("tx_id").join(pl.read_parquet(r / "scores.parquet"), on="tx_id", how="left", maintain_order="left")["score"].to_numpy()
        hit[r.name] = selected_mask(s, tx, day, 500, "daily")
    H = np.array(list(hit.values()))
    names = list(hit)
    best = np.mean([hit[n] for n in names if n.startswith("T03-rel")], axis=0)
    by = ["지급 방식", "금액 구간", "6시간대", "날짜(day)"] + (["송신 계좌 번호"] if x["src"].n_unique() < 40 else [])
    for c in by:
        for v in sorted(x[c].unique().to_list()):
            m = (x[c] == v).to_numpy()
            P = int((m & y).sum())
            tab.append({"구분": c, "값": v, "거래": int(m.sum()), "양성": P, "양성률": P / int(m.sum()), "T03 평균 적중": float(best[m & y].sum()),
                        "T03 상위500 안 거래": float(best[m].sum()), "T01~T05 한 번이라도 적중": int((H[:, m & y].any(axis=0)).sum())})
    pl.DataFrame(tab).write_csv(t / f"{bank}_errors_by_attr.csv")
    n_hit = H[:, y].sum(axis=0)
    pl.DataFrame({"적중한 실행 수": np.arange(len(names) + 1), "양성 거래 수": np.bincount(n_hit, minlength=len(names) + 1)}).write_csv(t / f"{bank}_common_miss.csv")
    print(bank, "실행", len(names), "모두 놓친 양성", int((n_hit == 0).sum()), "/", int(y.sum()))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--figs", type=Path, required=True)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--bank", nargs=3, action="append", required=True)
    a = ap.parse_args()
    a.figs.mkdir(parents=True, exist_ok=True)
    banks = [b[0] for b in a.bank]
    fig_ap(a.tables, banks, a.figs)
    fig_curve(a.tables, banks, a.figs)
    fig_perm(a.tables, banks, a.figs)
    fig_power(a.tables, a.figs)
    fig_b1(a.tables, banks, a.figs)
    for b, d, r in a.bank:
        errors(a.tables, b, Path(d), Path(r), a.csv)


if __name__ == "__main__":
    main()
