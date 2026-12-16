"""score_paper.py 의 저장된 점수로 자세한 표를 만든다. 학습 · 채점 없음. summarize_paper.py(은행별 AP · F1 · 발견 수)에 더하는 표다.

만드는 표(tables_detail/): 구간 × 은행 × 모델 × 시드의 AP · F1 · Precision · Recall · K건 발견, 날짜별, 양성 거래의 지급 방식별.
기준값: F1 · Precision · Recall 은 9/7~8 로 정한 thresholds.json 을 그대로 쓴다. 평가 구간에서 다시 맞추지 않는다.
기준선: random = 양성 비율(AP), K건을 아무렇게나 골랐을 때의 기댓값(발견 수).
        format = 학습 기간(9/1~6) 전체 거래에서 잰 지급 방식별 양성 비율을 점수로 쓴 것. 모델 없이 지급 방식만 아는 경우다.
동점: AP 는 같은 점수를 한 덩어리로 본다. K건 선정은 점수가 같으면 거래 번호가 작은 것부터 고른다. format 은 동점이 많아
      발견 수는 동점 묶음 안에서 아무렇게나 골랐을 때의 기댓값으로 잰다.
양성이 0건이면 AP · F1 · Recall 은 '계산 불가'. 은행 24곳은 모두 표에 남긴다.
"""
import argparse
import json
from pathlib import Path
import sys

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--study", type=Path, required=True)
p.add_argument("--raw", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--rehearse", action="store_true", help="9/7~8 로 코드만 확인한다. 검증 구간이라 성능으로 쓰지 않는다")
a = p.parse_args()
sys.dont_write_bytecode = True
sys.path.insert(0, str(a.study.resolve()))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from experiments.bank_detection.evaluation import selected_mask  # noqa: E402
from experiments.bank_detection.history import RAW_SCHEMA  # noqa: E402

KS, NA = (50, 100, 500), "계산 불가"
PART, SPLITS = ("dev", {"9/7~8(검증)": (6, 7)}) if a.rehearse else ("test", {"9/9~10": (8, 9), "9/11~18": (10, 17), "9/9~18": (8, 17)})


def expected_found(y, s, day, k):
    """날마다 점수순으로 K건. 동점 묶음이 K에 걸리면 그 묶음에서 아무렇게나 고른 기댓값."""
    total = 0.
    for d in np.unique(day):
        yy, ss, left = y[day == d], s[day == d], k
        for v in np.unique(ss)[::-1]:
            m = ss == v
            n = int(m.sum())
            total += yy[m].sum() * min(1., left / n)
            left -= n
            if left <= 0:
                break
    return float(total)


def rates(y, hit):
    """고정 기준값을 넘은 거래를 경보로 했을 때의 Precision · Recall · F1"""
    tp, alarms, pos = int((hit & (y == 1)).sum()), int(hit.sum()), int(y.sum())
    return {"alarms": alarms, "Precision": tp / alarms if alarms else None, "Recall": tp / pos if pos else None, "F1": 2 * tp / (alarms + pos) if pos else None}


def main():
    read = lambda name: json.loads((a.out / name).read_text(encoding="utf-8"))  # noqa: E731
    if not (a.out / f"done_{PART}.json").is_file():
        raise SystemExit("채점이 덜 끝남")
    jobs, banks, thresholds = read(f"done_{PART}.json")["models"], read("signature.json")["banks"], read("thresholds.json")
    lo, hi = min(v[0] for v in SPLITS.values()), max(v[1] for v in SPLITS.values())
    day = pl.col("timestamp").str.slice(8, 2).cast(pl.Int8) - 1
    raw = pl.scan_csv(a.raw, schema=RAW_SCHEMA, has_header=False, skip_rows=1, row_index_name="tx_id").filter(pl.col("timestamp").str.starts_with("2022/09/"))
    rate = dict(raw.filter(day <= 5).group_by("payment_format").agg(pl.col("is_laundering").mean()).collect().iter_rows())
    kind = raw.filter(day.is_between(lo, hi)).select(pl.col("tx_id").cast(pl.Int64), "payment_format").collect()
    print("학습 기간의 지급 방식별 양성 비율:", {k: round(v, 6) for k, v in sorted(rate.items(), key=lambda r: -r[1])}, flush=True)
    main_rows, day_rows, kind_rows = [], [], []
    for bank in banks:
        truth = None
        for job in ["format_s0", *jobs]:
            model, seed = job.rsplit("_s", 1)
            t = pl.read_parquet(a.out / PART / bank / f"{jobs[0] if model == 'format' else job}.parquet").with_columns(pl.col("tx_id").cast(pl.Int64))
            t = t.join(kind, on="tx_id", how="left", maintain_order="left")
            if t["payment_format"].null_count():
                raise SystemExit(f"{bank}: 원본에서 찾지 못한 거래가 있음")
            same = t.select("tx_id", "day", "y")
            if truth is not None and not truth.equals(same):
                raise SystemExit(f"{bank} {job}: 모델마다 거래나 정답이 다름")
            truth = same
            for split, (first, last) in SPLITS.items():
                q = t.filter(pl.col("day").is_between(first, last))
                y, d, tx, way = (q[c].to_numpy() for c in ("y", "day", "tx_id", "payment_format"))
                s = np.array([rate.get(w, 0.) for w in way], dtype=float) if model == "format" else q["score"].to_numpy().astype(float)
                n, pos, thr = len(y), int(y.sum()), None if model == "format" else thresholds[bank][job]
                base = {"split": split, "bank": bank, "model": model, "seed": int(seed)}
                picked = {k: (None if model == "format" else selected_mask(s, tx, d, k) if n else np.zeros(0, bool)) for k in KS}
                found = {f"found_{k}": expected_found(y, s, d, k) if m is None else int(y[m].sum()) for k, m in picked.items()}
                blank = {"alarms": None, "Precision": None, "Recall": None, "F1": None}
                main_rows.append({**base, "rows": n, "positives": pos, "AP_random": pos / n if pos else None, "AP": float(average_precision_score(y, s)) if pos else None,
                                  **(rates(y, s >= thr) if thr is not None and n else blank), **found,
                                  **{f"found_{k}_random": sum(min(k, int((d == i).sum())) * float(y[d == i].mean()) for i in np.unique(d)) for k in KS}})
                if model == "format":
                    continue
                for w in np.unique(way[y == 1]) if pos else []:
                    m = (way == w) & (y == 1)
                    kind_rows.append({**base, "payment_format": w, "positives": int(m.sum()), "over_threshold": int((m & (s >= thr)).sum()) if thr is not None else None, **{f"found_{k}": int((m & picked[k]).sum()) for k in KS}})
                if split == list(SPLITS)[-1]:                # 가장 긴 구간에서 날짜를 한 번씩만 센다
                    for i in np.unique(d):
                        m = d == i
                        day_rows.append({**base, "date": f"9/{i + 1}", "rows": int(m.sum()), "positives": int(y[m].sum()), "AP_random": float(y[m].mean()) if y[m].sum() else None,
                                         "AP": float(average_precision_score(y[m], s[m])) if y[m].sum() else None, **{f"found_{k}": int(y[m & picked[k]].sum()) for k in KS}})
    folder = a.out / ("tables_detail_rehearse" if a.rehearse else "tables_detail")
    folder.mkdir(exist_ok=True)
    for name, rows in (("by_bank_seed", main_rows), ("by_day", day_rows), ("by_payment_format", kind_rows)):
        f = pl.DataFrame(rows, infer_schema_length=None)
        show = [c for c in f.columns if c in ("AP", "F1", "Precision", "Recall", "AP_random", "alarms", "over_threshold")]
        f.with_columns(pl.col(c).cast(pl.String).fill_null(NA) for c in show).write_csv(folder / f"{name}.csv", include_bom=True)
        print(f"{name}.csv {f.height}행", flush=True)


if __name__ == "__main__":
    main()
