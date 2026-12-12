"""analyze_bias.py 의 CSV 로 그림을 만든다(PNG, 한국어). 사용: python scripts/bank070/plot_bias.py --dir <결과 폴더>"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

BLUE, ORANGE, GRAY, INK, SUB = "#2a78d6", "#eb6834", "#c2c2c2", "#191919", "#666666"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10, "axes.edgecolor": GRAY,
                     "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": False, "savefig.dpi": 160, "savefig.bbox": "tight"})
CUR = {"US Dollar": "미국 달러", "Euro": "유로", "Swiss Franc": "스위스 프랑", "Yuan": "위안", "Rupee": "루피", "Shekel": "셰켈",
       "UK Pound": "영국 파운드", "Ruble": "루블", "Yen": "엔", "Bitcoin": "비트코인", "Australian Dollar": "호주 달러",
       "Canadian Dollar": "캐나다 달러", "Mexican Peso": "멕시코 페소", "Saudi Riyal": "사우디 리얄", "Brazil Real": "브라질 헤알", "Cash": "현금", "Cheque": "수표", "Credit Card": "신용카드"}


def save(fig, p):
    fig.savefig(p)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    d = ap.parse_args().dir

    # 1. 조건별 양성 비율
    r = pl.read_csv(d / "t2_rates_train.csv", schema_overrides={"level": pl.String})
    n, k = r.filter(pl.col("factor") == "날짜").select(pl.col("n").sum(), pl.col("pos").sum()).row(0)
    fig, axs = plt.subplots(1, 4, figsize=(15, 5.2), gridspec_kw={"wspace": 0.55})
    for ax, f in zip(axs, ["지급 방식", "통화(=자기 계좌)", "금액 10분위(USD)", "시간대"]):
        g = r.filter(pl.col("factor") == f)
        yy = np.arange(g.height)[::-1]
        x = g["rate_per_10k"].to_numpy()
        ax.axvline(k / n * 1e4, color=GRAY, lw=1.2, zorder=0)
        ax.hlines(yy, g["lo_per_10k"], g["hi_per_10k"], color=BLUE, lw=2, alpha=0.45)
        ax.plot(x, yy, "o", color=BLUE, ms=6, mec="white", mew=1)
        ax.set_yticks(yy, [f"{CUR.get(v, v)}" + (f"  ({p}건)" if f != "시간대" else "") for v, p in zip(g["level"], g["pos"])], fontsize=8.5)
        ax.set_title(f, loc="left", fontsize=11)
        ax.set_xlabel("1만 건당 양성(95% 구간)")
        ax.set_xlim(0, None)
    fig.suptitle(f"070 학습 구간(9/2~5): 조건을 바꿔도 양성 비율은 전체 평균(회색 선, {k / n * 1e4:.1f}) 근처", x=0.07, ha="left", fontsize=13)
    save(fig, d / "fig1_rates_train.png")

    # 2. 자기 계좌 거래 비중과 양성 비중
    a = pl.read_csv(d / "t3_own_accounts.csv", schema_overrides={"level": pl.String}).sort("n")
    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    yy = np.arange(a.height)
    ax.barh(yy + 0.19, a["share_tx"] * 100, 0.34, color=BLUE, label="거래 비중")
    ax.barh(yy - 0.19, a["share_pos"] * 100, 0.34, color=ORANGE, label="양성 비중")
    for i, (p, v, w) in enumerate(a.select("pos", "share_pos", "share_tx").rows()):
        ax.text(max(v, w) * 100 + 0.6, i, f"양성 {p}건", va="center", fontsize=8.5, color=SUB)
    ax.set_yticks(yy, [CUR.get(v, v) for v in a["payment_currency"]])
    ax.set_xlabel("070이 보낸 학습 거래 중 비중(%)")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("070 자기 계좌 15개(통화마다 1개): 양성은 거래량에 비례", loc="left", fontsize=13)
    save(fig, d / "fig2_own_accounts.png")

    # 3. 매일 같은 거래가 반복됨
    t = pl.read_csv(d / "t1_recurrence_070.csv").filter(pl.col("day_a") >= 1)
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={"wspace": 0.3})
    lab = ["9/2", "9/3", "9/4", "9/5", "9/6", "9/7", "9/8"]
    for ax, title in zip(axs, ("뒤 날짜 거래 중 앞 날짜에도 똑같이 있던 비율(%)", "두 날 모두 양성인 거래 수(괄호: 무작위 기대)")):
        M = np.full((7, 7), np.nan)
        for x in t.to_dicts():
            i, j = x["day_a"] - 1, x["day_b"] - 1
            if "비율" in title:
                M[i, j] = x["common"] / x["n_b"] * 100
                txt = f"{M[i, j]:.0f}"
            else:
                M[i, j] = x["both_pos"]
                txt = f"{x['both_pos']}\n({x['expected_both']:.2f})"
            dark = "비율" in title and M[i, j] > 60
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, color="white" if dark else INK)
        ax.imshow(M, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef5fe", BLUE]), vmin=0, vmax=100 if "비율" in title else 10)
        ax.set_xticks(range(1, 7), lab[1:]); ax.set_yticks(range(6), lab[:-1]); ax.set_xlim(0.5, 6.5); ax.set_ylim(5.5, -0.5)
        ax.set_xlabel("뒤 날짜"); ax.set_ylabel("앞 날짜"); ax.set_title(title, loc="left", fontsize=11)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("070 거래는 날마다 계좌 · 금액까지 똑같이 반복되지만, 양성은 날마다 다른 거래에 붙는다", x=0.1, ha="left", fontsize=13, y=1.02)
    save(fig, d / "fig3_daily_repeat.png")

    # 4. 모델 신호(analyze_bias 가 끝까지 돌았을 때만)
    if not (d / "t8_model_signal_lodo.csv").exists():
        return print("t8 없음 — 그림 4 건너뜀")
    m = pl.read_csv(d / "t8_model_signal_lodo.csv")
    fig, ax = plt.subplots(figsize=(8, 2.9))
    for i, x in enumerate(m.to_dicts()[::-1]):
        lo, hi = x["null_auc_mean"] - 2 * x["null_auc_sd"], x["null_auc_mean"] + 2 * x["null_auc_sd"]
        ax.hlines(i, lo, hi, color=GRAY, lw=8, label="라벨이 무작위일 때(0.5 ± 2 표준편차, 이론값)" if i == 0 else None)
        ax.plot(x["auc"], i, "o", color=BLUE, ms=9, mec="white", mew=1.5, label="실제 라벨" if i == 0 else None)
        ax.text(x["auc"] + 0.012, i + 0.2, f"{x['auc']:.3f}", fontsize=9.5)
    ax.set_yticks(range(m.height), m["data"].to_list()[::-1])
    ax.set_xlim(0.4, 1.02); ax.set_ylim(-0.6, m.height - 0.3)
    ax.set_xlabel("ROC-AUC (학습 9/2~5 안에서 하루씩 빼고 예측)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    ax.set_title("같은 방법으로 재도 012에는 신호가 있고 070에는 없다", loc="left", fontsize=13)
    save(fig, d / "fig4_model_signal.png")
    print("그림 4장")


if __name__ == "__main__":
    main()
