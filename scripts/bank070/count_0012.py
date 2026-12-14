"""은행 0012 관련 거래 수를 원본 CSV의 은행 문자열로 정의별 · 기간별로 센다(읽기 전용).
사용: python -B scripts/bank070/count_0012.py --csv <HI-Small_Trans.csv> --out <폴더>
"""
import argparse
import sys
from pathlib import Path

import polars as pl

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True), ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
names = ["ts", "fb", "fa", "tb", "ta", "ar", "cr", "ap", "cp", "fmt", "y"]
lf = pl.scan_csv(a.csv, has_header=True, new_columns=names, infer_schema=False).select("ts", "fb", "tb", "y")
f12, t12, f0, t0 = pl.col("fb") == "012", pl.col("tb") == "012", pl.col("fb") == "0012", pl.col("tb") == "0012"
pat = r"^0*12$"                       # 정수로 12가 되는 모든 문자열
g = (lf.filter(pl.col("fb").str.contains(pat) | pl.col("tb").str.contains(pat))
     .group_by(pl.col("ts").str.slice(0, 10).alias("date"), "fb", "tb", "y").agg(n=pl.len()).collect(engine="streaming"))
print("정수 12가 되는 문자열:", sorted({v for c in ("fb", "tb") for v in g[c].unique().to_list() if v.lstrip("0") == "12"}))
g = g.with_columns(day=pl.col("date").str.slice(8, 2).cast(pl.Int32) - 1, y=pl.col("y").cast(pl.Int32))
D = {"A_0012_관여(보냄 또는 받음)": f0 | t0,
     "B_정수12로_추가되는_거래(0012 관여, 012 비관여)": (f0 | t0) & ~(f12 | t12),
     "C_겹침(012와 0012가 모두 관여)": (f0 | t0) & (f12 | t12),
     "C1_012→0012": f12 & t0, "C2_0012→012": f0 & t12,
     "D_0012가 보냄": f0, "E_0012가 받음": t0, "F_0012→0012": f0 & t0,
     "G_012_관여": f12 | t12, "H_정수12_관여": f0 | t0 | f12 | t12}
P = {"원본 전체": pl.lit(True), "10일(9/1~9/10)": pl.col("day") <= 9, "9/11 이후": pl.col("day") > 9, "9/1~9/8": pl.col("day") <= 7,
     "9/1(이력)": pl.col("day") == 0, "학습 9/2~5": pl.col("day").is_between(1, 4), "내부검증 9/6": pl.col("day") == 5,
     "평가 9/7~8": pl.col("day").is_between(6, 7), "9/7": pl.col("day") == 6, "9/8": pl.col("day") == 7, "Test 9/9~10": pl.col("day").is_between(8, 9)}
rows = []
for d, c in D.items():
    for p, q in P.items():
        s = g.filter(c & q)
        rows.append(dict(정의=d, 기간=p, 거래=int(s["n"].sum()), 양성=int(s.filter(pl.col("y") == 1)["n"].sum())))
r = pl.DataFrame(rows)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
r.write_csv(out / "t1_0012_counts.csv", include_bom=True)
by = g.filter(f0 | t0).group_by("date").agg(관여=pl.col("n").sum(), 양성=(pl.col("n") * pl.col("y")).sum(),
     겹침_012=pl.col("n").filter(f12 | t12).sum()).sort("date").with_columns(추가분=pl.col("관여") - pl.col("겹침_012"))
by.write_csv(out / "t1_0012_by_date.csv", include_bom=True)
pl.Config.set_tbl_rows(200); pl.Config.set_fmt_str_lengths(60)
print(r.pivot(on="기간", index="정의", values="거래")); print(r.pivot(on="기간", index="정의", values="양성")); print(by)
