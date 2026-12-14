"""공식 B1 파일(b1.parquet + manifest.json, 이재혁) 받은 직후 검사. 파일은 읽기만 한다. 라벨은 A 입력과 원본의 일치 확인에만 쓴다.

사용: PYTHONPATH=src python -B scripts/bank070/check_b1_official.py --b1-dir <b1.parquet · manifest.json 폴더> --data <070 A 폴더> --csv <HI-Small_Trans.csv> --out <폴더>
      [--temp] 우리가 만든 임시 파일로 시험할 때   [--selftest] 일부러 틀린 B1을 만들어 검사가 잡아내는지 확인
판정: FAIL 하나라도 있으면 종료 코드 1. WARN 은 사람이 볼 것. 결과 JSON = <out>/b1_check.json
정의(DATA_SPEC §9-4): 거래 시각 t 의 수취 계좌(원본 은행 문자열 + 계좌번호)가 [t-24시간, t) 에 전 은행 거래에서 받은 고유 송신 계좌 수.
  같은 분 거래 · 대상 거래 자신 · 미래 거래는 넣지 않는다. 창의 시작점 포함 여부와 자기 이체 처리는 명세에 없어 따로 알린다.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]
from build_b1 import scan  # noqa: E402
from whiteeye.features.b1 import COL, b1_unique_senders_24h  # noqa: E402
from whiteeye.utils import sha256_file  # noqa: E402

OFFICIAL = "b1_recv_uniq_senders_24h"
ROWS = 371_380
W = 1440
BAD_NAME = re.compile(r"label|launder|pattern|group_id|정답|라벨|sar|alert", re.I)


def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{p}.{k}" if p else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{p}[{i}]")
    else:
        yield p, x


class Ref:
    """원본에서 다시 만든 기준 값과 '흔한 잘못' 값들."""

    def __init__(self, csv, bank):
        lf = scan(csv)
        own = (pl.col("from_bank") == bank) | (pl.col("to_bank") == bank)
        self.q = lf.filter(own).collect(engine="streaming").sort("tx_id")
        r = lf.join(self.q.lazy().select("dk").unique(), on="dk", how="semi").collect(engine="streaming")
        self.r, self.bank = r.with_columns(own=own), bank

    def calc(self, r=None, t_shift=0, s_open=False, drop_self=False, future=False):
        """t_shift=1 → 같은 분 포함. s_open → 정확히 24시간 전 거래 제외. future → 창을 뒤로 24시간 옮김."""
        r = self.r if r is None else r
        if drop_self:
            r = r.filter(pl.col("sk") != pl.col("dk"))
        x = r.select("t", pl.col("sk").alias("src"), pl.col("dk").alias("dst"))
        q = self.q.select("tx_id", (pl.col("t") + t_shift + (W if future else 0)).alias("t"), pl.col("dk").alias("dst"))
        return b1_unique_senders_24h(x, q, W + t_shift - int(s_open))[COL].to_numpy()

    def variants(self):
        return {"본 정의 [t-24h, t)": self.calc(), "같은 분 거래 포함(위반)": self.calc(t_shift=1), "24시간 전 정각 제외 (t-24h, t)": self.calc(s_open=True),
                "자기 이체 제외": self.calc(drop_self=True), "미래 24시간을 셈(위반)": self.calc(future=True),
                "070 관여 거래만 셈(A에서 아는 값)": self.calc(self.r.filter("own"))}

    def direct(self, ids):
        """표본 거래를 파이썬 집합으로 다시 센다. 계산 코드와 따로 두 번째 근거."""
        q = {a: (t, d) for a, t, d in self.q.filter(pl.col("tx_id").is_in(list(ids))).select("tx_id", "t", "dk").iter_rows()}
        by = {}
        for s, d, t in self.r.filter(pl.col("dk").is_in(list({v[1] for v in q.values()}))).select("sk", "dk", "t").iter_rows():
            by.setdefault(d, []).append((t, s))
        return {a: len({s for u, s in by.get(d, []) if t - W <= u < t}) for a, (t, d) in q.items()}


def check(b1: pl.DataFrame, man: dict, ref: Ref, var: dict, A: pl.DataFrame, A_man: dict, file_hash: str | None, temp: bool):
    res = []
    add = lambda lv, name, det: res.append({"판정": lv, "항목": name, "내용": det})  # noqa: E731
    # 1. 파일 모양
    want = ["tx_id", OFFICIAL]
    add("PASS" if b1.columns == want else "FAIL", "열이 tx_id + B1 하나뿐(타행 정보 1열)", f"{b1.columns}")
    bad = [c for c in b1.columns if BAD_NAME.search(c)]
    add("FAIL" if bad else "PASS", "라벨 · 패턴 이름 열 없음", f"{bad}")
    if OFFICIAL not in b1.columns or "tx_id" not in b1.columns:
        return res
    add("PASS" if b1.height == ROWS else "FAIL", f"행 수 {ROWS:,}", f"{b1.height:,}")
    b1 = b1.with_columns(pl.col("tx_id").cast(pl.Int64))
    v0 = b1[OFFICIAL]
    add("PASS" if v0.null_count() == 0 and not (v0.dtype.is_float() and v0.is_nan().any()) else "FAIL", "빈 값 없음", f"null {v0.null_count()}")
    add("PASS" if (v0.drop_nulls() >= 0).all() and (v0.drop_nulls().cast(pl.Float64) % 1 == 0).all() else "FAIL", "0 이상 정수", f"{v0.dtype}, 최소 {v0.min()}, 최대 {v0.max()}")
    dup = b1.height - b1["tx_id"].n_unique()
    a_ids, b_ids = set(A["tx_id"].to_list()), set(b1["tx_id"].to_list())
    add("PASS" if not dup and a_ids == b_ids else "FAIL", "tx_id 가 A 입력과 1:1", f"중복 {dup}, A에만 {len(a_ids - b_ids)}, B1에만 {len(b_ids - a_ids)}")
    # 2. manifest
    kv = list(flat(man))
    hx = [(k, v) for k, v in kv if isinstance(v, str) and re.fullmatch(r"[0-9a-fA-F]{64}", v)]
    if file_hash:
        hit = [k for k, v in hx if v.lower() == file_hash]
        add("PASS" if hit else "FAIL" if [k for k, _ in hx if "b1" in k.lower()] else "WARN", "b1.parquet SHA256 = manifest", f"파일 {file_hash[:16]}… / manifest 일치 항목 {hit or '없음'} / 적힌 해시 {[(k, v[:12]) for k, v in hx]}")
    raw = A_man.get("raw_sha256", {}).get("HI-Small_Trans.csv")
    add("PASS" if raw and any(v.lower() == raw for _, v in hx) else "WARN", "원본 CSV SHA256 이 우리 원본과 같다고 적힘", f"우리 원본 {str(raw)[:16]}…")
    get = lambda pat: [(k, v) for k, v in kv if re.search(pat, k, re.I)]  # noqa: E731
    bk = get(r"bank")
    add("PASS" if any(str(v) == ref.bank for _, v in bk) else "WARN", "manifest 은행 = 원본 문자열", f"{bk}")
    add("PASS" if get(r"data_version") else "WARN", "data_version 기록", f"{get(r'data_version')} / A {A_man.get('data_version')}")
    rw = [(k, v) for k, v in get(r"row|count|n_tx") if isinstance(v, int)]
    add("PASS" if any(v == b1.height for _, v in rw) else "WARN", "manifest 행 수 = 파일", f"{rw}")
    add("PASS" if temp == bool(re.search("temp|임시|prelim", json.dumps(man, ensure_ascii=False), re.I)) else "WARN", "임시 · 공식 구분", f"--temp={temp}, {get(r'status')}")
    if b1.height != ref.q.height or dup or a_ids != b_ids:
        add("FAIL", "재계산 비교", "행이 맞지 않아 건너뜀")
        return res
    # 3. 전수 재계산과 흔한 잘못 대조
    v = ref.q.select("tx_id").join(b1, on="tx_id", how="left", maintain_order="left")[OFFICIAL].cast(pl.Float64).to_numpy()
    diff = {k: int((v != x).sum()) for k, x in var.items()}
    ok = diff["본 정의 [t-24h, t)"] == 0
    same = [k for k, n in diff.items() if n == 0]
    note = "" if ok else (f" → 이 정의와 전부 같음: {same}" if same else f" → 가장 가까운 정의: {min(diff, key=diff.get)}")
    soft = not ok and any(k.startswith(("24시간 전", "자기 이체")) for k in same)
    add("PASS" if ok else "WARN" if soft else "FAIL", f"전수 재계산 {len(v):,}건 일치", f"다른 행 {diff}{note}")
    # 4. 표본: 큰 값 · 0 · 무작위 · 070 이 받는 거래 · 같은 분에 같은 수취 계좌로 또 보낸 거래
    rng, q = np.random.default_rng(1214), ref.q
    mult = q.select(pl.len().over("dk", "t") > 1).to_series().to_numpy()
    pools = {"무작위": np.arange(len(v)), "값 0": np.flatnonzero(v == 0), "큰 값(상위 1%)": np.flatnonzero(v >= np.quantile(v, .99)),
             "은행이 받는 거래": np.flatnonzero((q["to_bank"] == ref.bank).to_numpy()), "같은 분 · 같은 수취 계좌": np.flatnonzero(mult), "9/7~8": np.flatnonzero((q["t"] >= 6 * W).to_numpy())}
    tx, sm = q["tx_id"].to_numpy(), {}
    for k, p in pools.items():
        i = rng.choice(p, min(60, len(p)), replace=False) if len(p) else np.array([], int)
        d = ref.direct(tx[i].tolist())
        sm[k] = [len(i), int(sum(d[int(tx[j])] != v[j] for j in i))]
    add("PASS" if not any(b for _, b in sm.values()) else "WARN" if soft else "FAIL", "표본을 원본에서 직접 다시 셈 [표본, 불일치]", f"{sm}")
    g = q.select("dk", "t").with_columns(v=pl.Series(v)).group_by("dk", "t").agg(pl.col("v").n_unique())["v"].max()
    add("PASS" if g == 1 else "FAIL", "같은 수취 계좌 · 같은 분이면 값이 같음", f"최대 서로 다른 값 {g}")
    k = var["070 관여 거래만 셈(A에서 아는 값)"]
    add("INFO", "A에서 이미 아는 값과 겹침", f"같은 거래 {float((v == k).mean()):.1%}, B1 < A값 {int((v < k).sum())}건(0이어야 함), 평균 {v.mean():.3f} 대 {k.mean():.3f}")
    return res


def check_A(data: Path, csv: Path, bank: str):
    """A 입력: 원본과 거래 · 정답 일치, 은행 문자열, 타행 정보가 없는지."""
    res = []
    add = lambda lv, name, det: res.append({"판정": lv, "항목": name, "내용": det})  # noqa: E731
    man = json.loads((data / "manifest.json").read_text("utf-8"))
    f = pl.read_parquet(data / "features.parquet").with_columns(pl.col("tx_id").cast(pl.Int64)).sort("tx_id")
    lab = pl.read_parquet(data / "labels.parquet").with_columns(pl.col("tx_id").cast(pl.Int64), pl.col("is_laundering").cast(pl.Int8)).sort("tx_id")
    raw = (pl.scan_csv(csv, has_header=True, infer_schema=False, new_columns=["ts", "fb", "fa", "tb", "ta", "ar", "cr", "ap", "cp", "fmt", "y"], row_index_name="tx_id")
           .filter((pl.col("fb") == bank) | (pl.col("tb") == bank)).filter(pl.col("ts").str.slice(8, 2).cast(pl.Int32) <= 8)
           .select(pl.col("tx_id").cast(pl.Int64), "fb", "tb", pl.col("y").cast(pl.Int8).alias("is_laundering")).collect(engine="streaming").sort("tx_id"))
    add("PASS" if f["tx_id"].equals(raw["tx_id"]) else "FAIL", "A 거래 = 원본 은행 문자열로 거른 거래", f"{f.height:,} / {raw.height:,}")
    add("PASS" if lab.select("tx_id", "is_laundering").equals(raw.select("tx_id", "is_laundering")) else "FAIL", "정답 = 원본", f"양성 {int(lab['is_laundering'].sum())}")
    add("PASS" if f["from_bank"].cast(pl.String).equals(raw["fb"]) and f["to_bank"].cast(pl.String).equals(raw["tb"]) else "FAIL", "은행 ID 문자열 보존", "")
    e = pl.read_parquet(data / "edges.parquet", columns=["tx_id", "t", "src", "dst"]).with_columns(pl.col("tx_id").cast(pl.Int64)).sort("dst", "t")
    # 타행 수취 계좌의 보낸 이력은 그 계좌가 우리 은행에 보낸 거래로만 알 수 있다. 값이 있으면 은행 거래만으로 센 값과 같아야 한다.
    seen = e.select(pl.col("src").alias("dst"), pl.col("t").alias("u"))
    o = f.filter(pl.col("dst_full_view") == 0).select("tx_id", "dst_out_cnt")
    k = (o.join(e.select("tx_id", "t", "dst"), on="tx_id").join(seen, on="dst", how="left").group_by("tx_id").agg(n=(pl.col("u") < pl.col("t")).sum()))
    o = o.join(k, on="tx_id").with_columns(pl.col("dst_out_cnt").cast(pl.Float64).fill_null(0))
    d = int((o["dst_out_cnt"] != o["n"]).sum())
    add("PASS" if o.height and d == 0 else "FAIL", "타행 수취 계좌의 보낸 건수 = 은행 거래로 본 것만(못 보면 빈 칸)", f"대상 {o.height:,}행, 값 있는 행 {int((o['n'] > 0).sum())}, 다른 행 {d}")
    c = e.with_columns(n=(pl.col("t").rank("min").over("dst") - 1).cast(pl.Float64)).sort("tx_id")["n"].to_numpy()
    d = int((np.nan_to_num(f["dst_in_cnt"].cast(pl.Float64).to_numpy(), nan=0) != c).sum())
    add("PASS" if d == 0 else "FAIL", "A의 수취 계좌 받은 건수 = 은행 거래만으로 다시 센 값(같은 분 제외)", f"다른 행 {d}")
    b = [x for x in f.columns if x.startswith("b1")]
    add("FAIL" if b else "PASS", "A 특성에 B1 열 없음", f"{b}")
    return res, f.select("tx_id"), man


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    for x in ("b1-dir", "data", "csv", "out"):
        ap.add_argument(f"--{x}", type=Path, required=True)
    ap.add_argument("--bank", default="070"), ap.add_argument("--temp", action="store_true"), ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    resA, A, A_man = check_A(a.data, a.csv, a.bank)
    ref = Ref(a.csv, a.bank)
    var = ref.variants()
    man = json.loads((a.b1_dir / "manifest.json").read_text("utf-8-sig"))
    f = a.b1_dir / "b1.parquet"
    b1 = pl.read_parquet(f)
    res = resA + check(b1, man, ref, var, A, A_man, sha256_file(f), a.temp)
    out = {"b1_file": str(f), "temp": a.temp, "manifest": man, "결과": res}
    for r in res:
        print(f"[{r['판정']}] {r['항목']}: {r['내용']}")
    if a.selftest:
        base = ref.q.select("tx_id").with_columns(pl.Series(OFFICIAL, var["본 정의 [t-24h, t)"]))
        B = {"정상": base, "같은 분 포함": base.with_columns(pl.Series(OFFICIAL, var["같은 분 거래 포함(위반)"])), "미래 거래": base.with_columns(pl.Series(OFFICIAL, var["미래 24시간을 셈(위반)"])),
             "070 거래만": base.with_columns(pl.Series(OFFICIAL, var["070 관여 거래만 셈(A에서 아는 값)"])), "한 행 중복": pl.concat([base[:-1], base[:1]]), "한 행 빠짐": base[:-1],
             "행 하나 값 +1": base.with_columns(pl.when(pl.int_range(pl.len()) == 12345).then(pl.col(OFFICIAL) + 1).otherwise(OFFICIAL).alias(OFFICIAL)),
             "타행 열 추가": base.with_columns(dst_other_amt=pl.lit(1.0)), "라벨 열 추가": base.with_columns(is_laundering=pl.lit(0)), "값 하나 null": base.with_columns(pl.when(pl.int_range(pl.len()) == 5).then(None).otherwise(OFFICIAL).alias(OFFICIAL))}
        st = {k: sorted({r["항목"] for r in check(x, man, ref, var, A, A_man, None, a.temp) if r["판정"] == "FAIL"}) for k, x in B.items()}
        out["selftest"] = st
        bad = [k for k, v in st.items() if (k == "정상") == bool(v)]
        for k, v in st.items():
            print(f"자체 시험 · {k}: {'통과' if not v else 'FAIL → ' + ' | '.join(v)}")
        print("자체 시험 결과:", "기대대로" if not bad else f"기대와 다름 {bad}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "b1_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    n = sum(r["판정"] == "FAIL" for r in res)
    print(f"FAIL {n} · WARN {sum(r['판정'] == 'WARN' for r in res)}")
    sys.exit(1 if n else 0)


if __name__ == "__main__":
    main()
