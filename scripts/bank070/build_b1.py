"""B1(수취 계좌의 직전 24시간 전 은행 고유 송신 계좌 수) 검증용 생성 · 검증. 공식 구현은 이재혁 담당, 라벨은 읽지 않는다.

사용: PYTHONPATH=src python scripts/bank070/build_b1.py --csv <HI-Small_Trans.csv> --bank 070 --out outputs/wk1212/b1_070
결과: b1.parquet(tx_id, b1) · a_known.parquet(같은 정의를 그 은행 관여 거래만으로 계산) · verify.json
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
from whiteeye import bank_view as bv  # noqa: E402
from whiteeye.features.b1 import COL, b1_unique_senders_24h  # noqa: E402

NAMES = ["timestamp", "from_bank", "from_account", "to_bank", "to_account"]


def scan(csv) -> pl.LazyFrame:
    """앞 5열만 문자열로(라벨 · 금액 열은 읽지 않음). tx_id = 데이터 행 순번. 계좌 키 = 원본 은행 문자열 + 계좌번호."""
    lf = pl.scan_csv(csv, infer_schema_length=0, row_index_name="tx_id", with_column_names=lambda c: [
        "timestamp", "from_bank", "from_account", "to_bank", "to_account", *[f"x{i}" for i in range(5, len(c))]])
    ts = pl.col("timestamp").str.strptime(pl.Datetime("us"), "%Y/%m/%d %H:%M")
    return lf.select("tx_id", *NAMES).select(
        pl.col("tx_id").cast(pl.Int64), (ts - pl.datetime(2022, 9, 1)).dt.total_minutes().cast(pl.Int32).alias("t"),
        "from_bank", "to_bank", (pl.col("from_bank") + ":" + pl.col("from_account")).alias("sk"),
        (pl.col("to_bank") + ":" + pl.col("to_account")).alias("dk")).filter(pl.col("t") < 8 * 1440)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    bank, t0 = bv.check_bank_id(a.bank), time.time()
    lf = scan(a.csv)
    tgt = lf.filter((pl.col("from_bank") == bank) | (pl.col("to_bank") == bank)).collect(engine="streaming").sort("tx_id")
    recv = lf.join(tgt.lazy().select("dk").unique(), on="dk", how="semi").collect(engine="streaming").sort("tx_id")
    keys = pl.concat([recv["sk"], recv["dk"], tgt["sk"]]).unique().sort()
    km = pl.DataFrame({"k": keys, "i": np.arange(len(keys), dtype=np.int32)})
    enc = lambda d: (d.join(km.rename({"k": "sk", "i": "src"}), on="sk", how="left", maintain_order="left")  # noqa: E731
                     .join(km.rename({"k": "dk", "i": "dst"}), on="dk", how="left", maintain_order="left"))
    R, Q = enc(recv), enc(tgt)
    b1 = b1_unique_senders_24h(R, Q)
    known = b1_unique_senders_24h(R.filter((pl.col("from_bank") == bank) | (pl.col("to_bank") == bank)), Q)
    a.out.mkdir(parents=True, exist_ok=True)
    b1.write_parquet(a.out / "b1.parquet")
    known.rename({COL: "a_known_unique_senders_24h"}).write_parquet(a.out / "a_known.parquet")
    issues = bv.check_b1_features(b1, Q["tx_id"])
    # 수작업 대조: 무작위 60건을 원본 문자열 행에서 파이썬 집합으로 다시 센다
    rng, bad, ex = np.random.default_rng(0), 0, []
    ok_days = Q.filter(pl.col("t") >= 1440)
    val = dict(b1.rows())
    for i in rng.choice(ok_days.height, 60, replace=False):
        q = ok_days.row(int(i), named=True)
        s = {r[0] for r in recv.filter(pl.col("dk") == q["dk"]).select("sk", "t").iter_rows() if q["t"] - 1440 <= r[1] < q["t"]}
        bad += len(s) != val[q["tx_id"]]
        if len(ex) < 6:
            ex.append({"tx_id": q["tx_id"], "t": q["t"], "direct": len(s), "feature": val[q["tx_id"]]})
    # 미래 절단: cut 이후 거래를 지우고 다시 계산해도 이전 값이 같아야 한다
    cuts = {}
    for cut in (2 * 1440 + 600, 4 * 1440 + 900, 6 * 1440 + 300):
        x = b1_unique_senders_24h(R.filter(pl.col("t") < cut), Q.filter(pl.col("t") < cut))
        cuts[cut] = x.equals(b1.filter(Q["t"] < cut))
    d = Q.select("tx_id", (pl.col("t") // 1440).alias("day"), "dst").join(b1, on="tx_id", maintain_order="left").join(
        known.rename({COL: "a"}), on="tx_id", maintain_order="left")
    tr = d.filter(pl.col("day").is_between(1, 5))
    ver = {"bank_id": bank, "rows": b1.height, "check_b1_features": issues, "manual_checked": 60, "manual_mismatch": int(bad), "examples": ex,
           "future_cut_equal": cuts, "labels_read": False,
           "day1_5": {"same_as_a_known_share": float((tr[COL] == tr["a"]).mean()), "b1_nonzero_share": float((tr[COL] > 0).mean()),
                      "a_known_nonzero_share": float((tr["a"] > 0).mean()), "b1_minus_a_mean": float((tr[COL] - tr["a"]).mean()),
                      "pearson": float(tr.select(pl.corr(COL, "a")).item() or 0),
                      "b1_quantiles": [float(tr[COL].quantile(q)) for q in (0.5, 0.9, 0.99, 1.0)]},
           "daily_mean_b1": {int(k): float(v) for k, v in d.group_by("day").agg(pl.col(COL).mean()).sort("day").iter_rows()},
           "receivers": int(d["dst"].n_unique()), "sec": round(time.time() - t0, 1)}
    (a.out / "verify.json").write_text(json.dumps(ver, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(ver, ensure_ascii=False, indent=1))
    if issues or bad or not all(cuts.values()):
        sys.exit("B1 검증 실패")


if __name__ == "__main__":
    main()
