"""딥러닝 실행끼리의 짝 비교(EVAL_PLAN 의 주 비교). 학습 · 채점은 하지 않고 저장된 scores.parquet 만 읽는다.

  python scripts/bank070/compare_dl.py --data <은행 폴더> ... --out <run_dl 의 --out> [--final]
  기본은 9/6(확인용). --final 은 results_final.csv 를 만든 뒤(eval_dl.py --final) 같은 점수로 9/7~8 을 비교한다.

점수: 시드마다 날짜 안 백분위 순위(동점 = 평균 순위)를 내고 평균한 것. 원본 줄 순서(tx_id)에 정답 정보가 있어 동점을 tx_id 로 나누지 않는다.
AP 차이: 날짜 · 정답별로 층을 나눈 부트스트랩 2,000번의 95% 구간과 양측 p. 상위 K: 시드 평균 순위의 적중 양성 집합 McNemar(정확) p.
Holm 보정은 은행 · 질문 안에서 한다. 양성끼리 계좌나 패턴을 공유하면 독립이 아니므로 구간은 실제보다 좁을 수 있다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import binomtest, rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_dl import candidates  # noqa: E402
from whiteeye.bank_view import tie_report  # noqa: E402

KS = (50, 100, 500)
_nomsg = {"gine_mean_tx": "gine_tx__nomsg", "gine_mean_full": "gine_full__nomsg"}     # 평균 GINE 은 메시지를 막으면 GINE 과 계산이 같다
_GNN = ("gine_tx", "gine_full", "gine_mean_tx", "gine_mean_full", "gat_pyg_tx", "gat_pyg_full", "pna_pyg_tx", "pna_pyg_full")
PAIRS = [("RQ1 모델", m, "resmlp_tx_hist_rel") for m in _GNN if m.endswith("_full")]
PAIRS += [("RQ2 메시지 차단", m, _nomsg.get(m, f"{m}__nomsg")) for m in _GNN]
PAIRS += [("RQ2 계좌 섞기", m, f"{m}__nodeperm_daily") for m in _GNN if m != "gine_mean_tx"]
PAIRS += [("RQ3 무증강 대비", f"aug_{a}_x{k}", "aug_none") for k in (3, 9) for a in ("weighted", "replicate", "interpolate", "gan", "gan_neg")]
PAIRS += [("RQ3 GAN 대조", f"aug_gan_x{k}", f"aug_{a}_x{k}") for k in (3, 9) for a in ("replicate", "gan_neg")]


def day_rank(s, day) -> np.ndarray:
    r = np.empty(len(s))
    for d in np.unique(day):
        i = np.flatnonzero(day == d)
        r[i] = 1 - (rankdata(-s[i]) - 1) / len(i)
    return r


class WeightedAP:
    """가중 AP(동점은 한 덩어리). 가중치가 모두 1 이면 average_precision 과 같다."""

    def __init__(self, y, s):
        self.o = np.argsort(-s, kind="stable")
        self.y = np.asarray(y, float)[self.o]
        v = np.asarray(s)[self.o]
        self.end = np.r_[np.flatnonzero(np.diff(v)), len(v) - 1]

    def __call__(self, w) -> float:
        w = w[self.o]
        tp, n = np.cumsum(w * self.y)[self.end], np.cumsum(w)[self.end]
        return float(np.sum(np.diff(np.r_[0.0, tp]) * tp / np.maximum(n, 1e-12)) / tp[-1])


def top_k(s, day, k) -> np.ndarray:
    """날짜별 상위 K 에 들어갈 확률(경계 동점은 같은 확률로 나눔)."""
    p = np.zeros(len(s))
    for d in np.unique(day):
        i = np.flatnonzero(day == d)
        kk = min(k, len(i))
        cut = np.sort(s[i])[::-1][kk - 1]
        above, at = s[i] > cut, s[i] == cut
        p[i[above]] = 1.0
        p[i[at]] = (kk - above.sum()) / at.sum()
    return p


def holm(p) -> np.ndarray:
    o, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        out[i] = min(run, 1.0)
    return out


def compare(data: Path, out: Path, final: bool, reps: int = 2000) -> tuple[pl.DataFrame, pl.DataFrame]:
    man = json.loads((data / "manifest.json").read_text("utf-8"))
    runs = out / man["data_version"]
    if final and not (runs / "results_final.csv").exists():
        raise SystemExit("먼저 eval_dl.py --final 로 채점한다")
    cand = candidates(data, [6, 7] if final else [5])
    y, day, tx = cand["is_laundering"].to_numpy().astype(int), cand["day"].to_numpy(), cand["tx_id"].to_numpy()
    need = {m for _, a, b in PAIRS for m in (a, b)} | {"resmlp_tx", "resmlp_tx_hist"}
    S = {}
    for f in sorted(runs.glob("*/*/DONE")):
        name, seed = f.parent.name.rsplit("_s", 1)
        if name in need:
            s = cand.select("tx_id").join(pl.read_parquet(f.parent / "scores.parquet").with_columns(pl.col("tx_id").cast(pl.Int64)),
                                          on="tx_id", how="left", maintain_order="left")["score"].to_numpy()
            if np.isnan(s).any():
                raise RuntimeError(f"{f.parent.name}: 점수가 후보를 덮지 않음")
            S.setdefault(name, {})[int(seed)] = s
    rng = np.random.default_rng(20261212)
    strata = [np.flatnonzero((day == d) & (y == v)) for d in np.unique(day) for v in (0, 1)]
    W = np.empty((reps, len(y)), np.int16)
    for r in range(reps):
        for i in strata:
            W[r, i] = np.bincount(rng.integers(0, len(i), len(i)), minlength=len(i))
    one, info, boot, sel, rows = np.ones(len(y)), {}, {}, {}, []
    for m, d in S.items():
        f = {sd: WeightedAP(y, s) for sd, s in d.items()}
        e = np.mean([day_rank(s, day) for s in d.values()], axis=0)
        w = WeightedAP(y, e)
        boot[m] = np.array([w(W[r].astype(float)) for r in range(reps)])
        sel[m] = {k: top_k(e, day, k) for k in KS}
        aps = [g(one) for g in f.values()]
        tie = {k: [tie_report(y, s, tx, day, k) for s in d.values()] for k in KS}
        info[m] = w(one)
        rows.append({"bank_id": man["bank_id"], "run": m, "seeds": len(d), "ap_seed_mean": float(np.mean(aps)), "ap_seed_min": min(aps),
                     "ap_seed_max": max(aps), "ap_rank_avg": info[m], "ap_lo": float(np.quantile(boot[m], 0.025)),
                     "ap_hi": float(np.quantile(boot[m], 0.975)),
                     **{f"hits{k}": float(np.mean([sum(x["hits"] for x in t) for t in tie[k]])) for k in KS},
                     **{f"hits{k}_random_tie": float(np.mean([sum(x["hits_random_tie"] for x in t) for t in tie[k]])) for k in KS}})
    comp = []
    for q, a, b in PAIRS:
        if a not in S or b not in S:
            continue
        dd = boot[a] - boot[b]
        p = min(1.0, 2 * (min((dd <= 0).sum(), (dd >= 0).sum()) + 1) / (reps + 1))
        sa, sb = [x[m] for m, x in ((a, S), (b, S))]
        va, vb = [[WeightedAP(y, s)(one) for s in x.values()] for x in (sa, sb)]
        r = {"bank_id": man["bank_id"], "question": q, "a": a, "b": b, "diff_ap": info[a] - info[b], "lo": float(np.quantile(dd, 0.025)),
             "hi": float(np.quantile(dd, 0.975)), "p": p, "seed_ranges_apart": min(va) > max(vb) or min(vb) > max(va)}
        for k in KS:
            pa, pb = (sel[m][k][y == 1] >= 0.5 for m in (a, b))
            n10, n01 = int((pa & ~pb).sum()), int((pb & ~pa).sum())
            r |= {f"only_a_{k}": n10, f"only_b_{k}": n01, f"mcnemar_p_{k}": binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0}
        comp.append(r)
    c = pl.DataFrame(comp)
    c = pl.concat([g.with_columns(pl.Series("p_holm", holm(g["p"].to_numpy()))) for g in c.partition_by("question", maintain_order=True)])
    t = pl.DataFrame(rows).sort("run")
    tag = "final" if final else "inner"
    t.write_csv(runs / f"compare_{tag}_models.csv")
    c.write_csv(runs / f"compare_{tag}_pairs.csv")
    return t, c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with pl.Config(tbl_rows=100, tbl_cols=20, tbl_width_chars=220, fmt_str_lengths=40, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
        for d in a.data:
            t, c = compare(d, a.out, a.final, a.reps)
            print(t.drop("bank_id"), c.select("question", "a", "b", "diff_ap", "lo", "hi", "p_holm", "seed_ranges_apart", "only_a_50", "only_b_50",
                                              "only_a_500", "only_b_500"), sep="\n", flush=True)


if __name__ == "__main__":
    main()
