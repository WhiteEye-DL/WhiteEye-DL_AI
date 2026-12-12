"""run_dl.py 점수 채점 · 집계(학습과 분리). 순위 · 적중 수는 whiteeye.bank_view.evaluate_bank 를 그대로 쓴다.

  python scripts/bank070/eval_dl.py --data <070A 폴더> [<012A 폴더> ...] --out <run_dl 의 --out>            # 9/6 만(선택용)
  python scripts/bank070/eval_dl.py --data ... --out ... --final "고른 설정과 이유"                          # 9/7~8 (설정 고정 뒤 1회)

결과: <out>/<data_version>/results_inner.csv 또는 results_final.csv (같은 열, 실행 · 시드 · 날짜마다 한 줄)
  ap · tp_50 … tp_500   그 구간의 AP 와 하루 상위 K 적중 수(합계 행은 날짜 합)
  random_ap, random_ap_hi   무작위 순위 2,000번의 평균 · 97.5% 값(하루 순위를 따로 섞지 않고 구간 전체를 섞음)
  random_tp_500         무작위로 골랐을 때 기대 적중 수
  perm_ap, perm_ref, perm_n   라벨 순열 실행의 평균 AP, 기준 실행 이름, 시드 수
      9/6   순열 실행도 섞은 9/6 라벨로 최고 에폭을 골랐으므로 그때의 9/6 AP(선택된 최댓값끼리 비교)
      9/7~8 순열로 학습한 모델을 실제 라벨로 채점한 값
  train_ap · best_epoch · epochs_run · sec · sec_per_epoch · gpu_peak_mb   학습 기록
신호 주입 실행(__inject · __relinj)은 9/6 표에만 넣는다. __relinj · __permlabel 의 9/6 값은 그 실행이 쓴 라벨 기준이다(label 열).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.bank_view import evaluate_bank  # noqa: E402
from whiteeye.utils import save_json  # noqa: E402

KS = (50, 100, 200, 500)


def candidates(data: Path, days) -> pl.DataFrame:
    k = pl.col("tx_id").cast(pl.Int64)
    e = pl.scan_parquet(data / "edges.parquet").select(k, pl.col("day").cast(pl.Int32)).filter(pl.col("day").is_in(days))
    return e.join(pl.scan_parquet(data / "labels.parquet").select(k, "is_laundering"), on="tx_id", how="left").sort("tx_id").collect()


def random_ap(n: int, p: int, reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    """무작위 순위 AP 의 평균과 97.5% 값(동점 없음): 양성 p 개의 순위만 뽑아 i / 순위_i 를 평균한다."""
    if not p:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    v = [float(np.mean(np.arange(1, p + 1) / np.sort(rng.choice(n, p, replace=False) + 1))) for _ in range(reps)]
    return float(np.mean(v)), float(np.quantile(v, 0.975))


def perm_reference(name: str, have: set) -> str | None:
    """같은 모델군의 순열 실행 이름. 입력 · 통제가 다른 실행도 같은 모델의 순열 실행을 기준으로 쓴다(perm_ref 에 이름을 남김)."""
    fam = next((f for f in ("resmlp", "gine_mean", "gine", "gat_pyg", "pna_pyg") if name.startswith(f)), None)
    hit = sorted(h for h in have if fam and h.startswith((f"{fam}_full", f"{fam}_tx")) and h.endswith("__permlabel"))
    return hit[0] if hit and not any(t in name for t in ("__inject", "__relinj")) else None


def evaluate_folder(data: Path, out: Path, final: str | None) -> pl.DataFrame:
    man = json.loads((data / "manifest.json").read_text("utf-8"))
    runs = out / man["data_version"]
    days, tag = ([6, 7], "final") if final else ([5], "inner")
    cand = candidates(data, days)
    rand = {}
    rows = []
    for f in sorted(runs.glob("*/*/DONE")):
        rd = f.parent
        name, seed = rd.name.rsplit("_s", 1)
        own = "permuted" if "__permlabel" in name else "relational" if "__relinj" in name else "real"
        if final and ("__inject" in name or own == "relational"):
            continue
        m = json.loads((rd / "metrics_inner.json").read_text("utf-8"))
        base = {"bank_id": man["bank_id"], "stage": rd.parent.name, "run": name, "seed": int(seed),
                "label": "real" if final else own}
        tail = {"train_ap": m.get("train_ap_at_best"), "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"], "sec": m["sec"],
                "sec_per_epoch": m.get("sec_per_epoch"), "gpu_peak_mb": m["gpu_peak_mb"], "device": m["device"],
                "data_version": man["data_version"], "status": "preliminary"}
        if not final and own != "real":          # 바뀐 라벨로 잰 값은 실행할 때 기록한 것을 쓴다
            tp = m.get("tp_inner_own_label") or {}
            rows.append({**base, "day": "2022-09-06", "n_candidates": m["n_inner"], "n_positives": m["pos_inner"], "ap": m["inner_ap_0906"],
                         **{f"tp_{k}": tp.get(str(k)) for k in KS}, "min_daily_unique_scores": None, **tail})
            continue
        s = pl.read_parquet(rd / "scores.parquet").join(cand.select("tx_id"), on="tx_id", how="semi")
        uniq = {str(r[0]): r[1] for r in s.join(cand.select("tx_id", "day"), on="tx_id").group_by("day").agg(pl.col("score").n_unique()).rows()}
        ev = evaluate_bank(cand, s, bank=man["bank_id"], scenario="A", model_id=name, run_id=rd.name, ks=KS, eval_days=tuple(days))
        want = sorted({r["day"] for r in ev}) if final else ["2022-09-06"]
        for d in want:
            r = [x for x in ev if x["day"] == d]
            rows.append({**base, "day": d, "n_candidates": r[0]["n_candidates"], "n_positives": r[0]["n_positives"], "ap": r[0]["ap"],
                         **{f"tp_{x['k']}": x["n_tp"] for x in r}, "min_daily_unique_scores": min(uniq.values()), **tail})
        # GPU 는 배치 경계에 따라 점수 끝자리가 달라 AP 가 조금 다를 수 있다. 5% 넘게 다르면 저장 · 채점 오류로 본다
        if not final and abs(rows[-1]["ap"] - m["inner_ap_0906"]) > 0.05 * m["inner_ap_0906"]:
            raise RuntimeError(f"{rd.name}: 저장한 점수의 9/6 AP {rows[-1]['ap']} ≠ 학습 때 값 {m['inner_ap_0906']}")
    if not rows:
        raise SystemExit(f"끝난 실행이 없음: {runs}")
    have = {r["run"] for r in rows}
    for r in rows:
        key = (r["n_candidates"], r["n_positives"])
        rand.setdefault(key, random_ap(*key))
        r["random_ap"], r["random_ap_hi"] = rand[key]
        per_day = len(days) if r["day"] == "all" else 1
        r["random_tp_500"] = 500 * per_day * r["n_positives"] / r["n_candidates"]
        ref = perm_reference(r["run"], have)
        v = [x["ap"] for x in rows if x["run"] == ref and x["day"] == r["day"]]
        r.update(perm_ref=ref, perm_ap=float(np.mean(v)) if v else None, perm_n=len(v))
    first = ["bank_id", "stage", "run", "seed", "day", "label", "n_candidates", "n_positives", "ap", "random_ap", "random_ap_hi", "perm_ap",
             "perm_ref", "perm_n", *[f"tp_{k}" for k in KS], "random_tp_500", "train_ap"]
    df = pl.DataFrame(rows, infer_schema_length=None)
    df = df.select(*first, *[c for c in df.columns if c not in first])
    df.write_csv(runs / f"results_{tag}.csv")
    if final:
        save_json({"reason": final, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_runs": len({(r["run"], r["seed"]) for r in rows})},
                  runs / "results_final_note.json")
    print(f"→ {runs / f'results_{tag}.csv'}")
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, nargs="+")
    ap.add_argument("--out", type=Path, required=True, help="run_dl.py 의 --out")
    ap.add_argument("--final", metavar="사유", help="평가일(9/7~8) 채점. 선택을 마친 설정을 적는다(파일에 기록)")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for d in a.data:
        df = evaluate_folder(d, a.out, a.final)
        sm = (df.filter(pl.col("day") == ("all" if a.final else "2022-09-06")).group_by(["stage", "run"], maintain_order=True)
              .agg(pl.len().alias("seeds"), pl.col("ap").mean().alias("ap_mean"), pl.col("ap").min().alias("ap_min"),
                   pl.col("ap").max().alias("ap_max"), pl.col("random_ap").first(), pl.col("perm_ap").first(),
                   pl.col("tp_500").mean().alias("tp500"), pl.col("n_positives").first().alias("pos"),
                   pl.col("train_ap").mean(), pl.col("sec").mean()))
        with pl.Config(tbl_rows=300, tbl_cols=20, tbl_width_chars=200, fmt_str_lengths=50, tbl_hide_dataframe_shape=True):
            print(f"은행 {df['bank_id'][0]} · {'9/7~8 합산' if a.final else '9/6(에폭 중 최고값)'}", sm, sep="\n")


if __name__ == "__main__":
    main()
