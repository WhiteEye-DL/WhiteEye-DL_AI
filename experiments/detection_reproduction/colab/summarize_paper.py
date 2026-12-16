"""score_paper.py --open-test 의 점수를 표로 만든다. 학습 · 채점 없음.

F1 은 1단계에서 9/7~8 로 정한 기준값(thresholds.json)을 그대로 쓴다. 평가 구간에서 다시 맞추지 않는다.
무작위 기준: AP = 양성 비율, F1 = 모든 거래를 경보로 했을 때(무작위가 얻을 수 있는 가장 높은 기댓값), 발견 수 = 그날 K건을 아무렇게나 골랐을 때의 기댓값.
CSV 를 엑셀로 바로 열면 은행 ID 앞의 0 이 사라져 012 와 0012 가 같아 보인다. 텍스트로 가져온다.
"""
import argparse
import json
from pathlib import Path
import sys

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--study", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--rehearse", action="store_true", help="9/9 이후 대신 9/7~8 로 코드만 확인한다. 검증 구간이라 성능으로 쓰지 않는다")
a = p.parse_args()
sys.dont_write_bytecode = True
sys.path.insert(0, str(a.study.resolve()))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from whiteeye.evaluate import ap_auc, at_k, selected_mask, threshold_metrics  # noqa: E402

KS, SAME, NA = (50, 100, 200, 500, 1000), 0.001, "계산 불가"
PART, SPLITS = ("dev", {"9/7~8(검증)": (6, 7)}) if a.rehearse else ("test", {"9/9~10": (8, 9), "9/11~18": (10, 17), "9/9~18": (8, 17)})
PAIRS = (("gine_gan", "gine"), ("lightgbm", "gine"), ("gine", "gat"))        # 메인 실험(PLAN_0909.md)과 같은 비교
VALUE = ["AP", "F1", *[f"found_{k}" for k in KS]]
pl.Config.set_tbl_rows(120), pl.Config.set_tbl_cols(30), pl.Config.set_tbl_width_chars(220), pl.Config.set_float_precision(3)


def main():
    read = lambda name: json.loads((a.out / name).read_text(encoding="utf-8"))  # noqa: E731
    if not (a.out / f"done_{PART}.json").is_file():
        raise SystemExit("채점이 덜 끝남")
    jobs, banks, thresholds = read(f"done_{PART}.json")["models"], read("signature.json")["banks"], read("thresholds.json")
    out = []
    for bank in banks:
        for job in jobs:
            model, seed = job.rsplit("_s", 1)
            t, thr = pl.read_parquet(a.out / PART / bank / f"{job}.parquet"), thresholds[bank][job]
            for split, (lo, hi) in SPLITS.items():
                y, s, day, tx = (t.filter(pl.col("day").is_between(lo, hi))[k].to_numpy() for k in ("y", "score", "day", "tx_id"))
                n, pos = len(y), int(y.sum())
                share = [(int((day == d).sum()), int(y[day == d].sum())) for d in np.unique(day)]
                row = {"split": split, "bank": bank, "model": model, "seed": int(seed), "rows": n, "positives": pos,
                       "AP_random": pos / n if pos else None, "F1_random": 2 * pos / (pos + n) if pos else None, **{f"found_{k}_random": sum(min(k, i) * j / i for i, j in share) for k in KS},
                       "AP": ap_auc(y, s)["average_precision"], "F1": threshold_metrics(y, s, thr)["f1"] if pos and thr is not None else None, "threshold_9_7_8": thr}
                out.append(row | {f"found_{k}": at_k(y, selected_mask(s, tx, day, k))["hits"] if n else 0 for k in KS})
    raw = pl.DataFrame(out, infer_schema_length=None, schema_overrides={k: pl.Float64 for k in ("AP", "F1", "AP_random", "F1_random", "threshold_9_7_8")})
    chance = ["AP_random", "F1_random", *[f"found_{k}_random" for k in KS]]
    mean = raw.group_by("split", "bank", "model", maintain_order=True).agg(pl.len().alias("seeds"), pl.col("rows", "positives", *chance).first(), pl.col(VALUE).mean(), pl.col("AP").std().alias("AP_sd"))
    tables = a.out / ("tables_rehearse" if a.rehearse else "tables")
    tables.mkdir(exist_ok=True)

    def write(frame, name):
        show = [pl.when(pl.col(c).is_null()).then(pl.lit(NA)).otherwise(pl.col(c).cast(pl.String)).alias(c) for c in frame.columns if c in ("AP", "F1", "AP_random", "F1_random", "threshold_9_7_8")]
        frame.with_columns(show).write_csv(tables / name, include_bom=True)

    write(raw, "by_bank_seed.csv")
    write(mean, "by_bank.csv")
    if a.rehearse:
        print("9/7~8 은 모델과 기준값을 고른 구간이다. 아래 값은 코드 확인용이며 성능으로 쓰지 않는다.")
    models, summary = list(dict.fromkeys(mean["model"])), []
    for split in SPLITS:
        m = mean.filter(pl.col("split") == split)
        for c in ("AP", "F1"):
            wide = m.pivot(on="model", index=["bank", "rows", "positives", f"{c}_random"], values=c).sort("positives", "bank", descending=[True, False])
            wide = wide.with_columns(pl.col(q).round(4).cast(pl.String).fill_null(NA) for q in (f"{c}_random", *models))
            wide.write_csv(tables / f"{c}_{split.split('(')[0].replace('/', '').replace('~', '_')}.csv", include_bom=True)
            print(f"\n== {split} {c}(시드 평균): 은행 {wide.height}곳, 양성 {wide['positives'].sum()}건(은행별 시야 합)\n", wide)
        has = m.filter(pl.col("positives") > 0)
        print(f"\n-- 은행 평균 AP · F1(계산 불가는 뺌)과 발견 수 합. 무작위 포함\n", has.group_by("model", maintain_order=True).agg(
            pl.col("AP").count().alias("AP_banks"), pl.col("AP_random", "AP").mean(), pl.col("F1").count().alias("F1_banks"), pl.col("F1_random").filter(pl.col("F1").is_not_null()).mean(), pl.col("F1").mean(),
            pl.col("positives").sum(), *[pl.col(f"found_{k}{q}").sum() for k in KS for q in ("_random", "")]))
        for c in VALUE:
            w = has.pivot(on="model", index="bank", values=c).drop_nulls()
            for x, base in PAIRS:
                if x not in w.columns or base not in w.columns:
                    continue
                for scope, part in (("전체", w), ("001 · 012 · 070 제외", w.filter(~pl.col("bank").is_in(["001", "012", "070"])))):
                    v = (part[x] - part[base]).to_numpy()
                    if not len(v):
                        continue
                    tie = SAME if c == "AP" else 1e-9
                    lo, hi = np.quantile(v[np.random.default_rng(0).integers(len(v), size=(10_000, len(v)))].mean(1), (.025, .975))
                    summary.append({"split": split, "value": c, "pair": f"{x} - {base}", "scope": scope, "banks": len(v), "higher": int((v >= tie).sum()), "lower": int((v <= -tie).sum()),
                                    "same": int((abs(v) < tie).sum()), "mean": float(v.mean()), "lo95": float(lo), "hi95": float(hi), "total": float(v.sum())})
    if summary:
        s = pl.DataFrame(summary)
        s.write_csv(tables / "summary.csv", include_bom=True)
        print("\n== AP 차이 요약(은행별 시드 평균)\n", s.filter(pl.col("value") == "AP").drop("value", "total"))
    print(f"\n시드별 값: {tables / 'by_bank_seed.csv'} ({raw.height}행)")


if __name__ == "__main__":
    main()
