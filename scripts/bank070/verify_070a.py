"""은행 고정 시야 A 임시 데이터 검증. 하나라도 실패하면 종료 코드 1. 결과는 JSON 으로 남긴다.

사용: PYTHONPATH=src python scripts/bank070/verify_070a.py --bank 070 [--raw <원본 폴더>] [--processed <HI-Small 공통 가공 폴더>] --report <json>
공통 가공 폴더(env_B_bank70)가 없거나 은행이 070 이 아니면 그 대조는 건너뛰고 건너뛴 사실을 남긴다.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.bank_view import (RECORDED_POSITIVES, bank_candidates, check_candidate_counts, integer_merge_effect,  # noqa: E402
                                read_raw_bank_columns)
from whiteeye.data import bank070 as B  # noqa: E402
from whiteeye.utils import data_path, processed_dir, sha256_file  # noqa: E402

BANK, CSV, PROC = "070", None, None            # main 에서 채움
EVAL_ROWS = {"070": 99_452, "012": 20_923}     # 총괄 · DATA §9-2 기록값
RES: list[dict] = []
sys.stdout.reconfigure(encoding="utf-8")


def rec(name, ok, detail):
    RES.append({"check": name, "ok": bool(ok), "detail": detail})
    print(("OK  " if ok else "실패 ") + name, "—", detail, flush=True)


def diff_cols(a: pl.DataFrame, b: pl.DataFrame, cols, rtol=1e-5, atol=1e-5) -> dict:
    """null 위치까지 비교. 다른 열 → (다른 행 수, 최대 절대차)."""
    bad = {}
    for c in cols:
        x, y = (d[c].cast(pl.Float64).fill_null(np.nan).to_numpy() for d in (a, b))
        ne = ~(np.isclose(x, y, rtol=rtol, atol=atol) | (np.isnan(x) & np.isnan(y)))
        if ne.any():
            bad[c] = [int(ne.sum()), float(np.nanmax(np.abs(x - y)))]
    return bad


def check_basic(F, L, man, out: Path):
    raw = read_raw_bank_columns(CSV)
    cand = bank_candidates(raw, BANK, days=range(0, 8))
    n_raw = raw.height
    mix = integer_merge_effect(raw.filter(pl.col("day") <= 7), BANK)
    del raw
    issues = check_candidate_counts(cand, RECORDED_POSITIVES[BANK])
    ev = cand.filter(pl.col("day").is_in([6, 7]))
    rec(f"기록값 대조 {RECORDED_POSITIVES[BANK]} · 평가 {EVAL_ROWS[BANK]:,}건",
        not issues and ev.height == EVAL_ROWS[BANK], {"issues": issues, "eval_rows": ev.height, "counts": man["counts"]})
    same = cand.sort("tx_id").select(pl.col("tx_id").cast(pl.Int64), pl.col("day").cast(pl.Int64), "from_bank", "to_bank",
                                     pl.col("is_laundering").cast(pl.Int64))
    mine = F.join(L, on="tx_id").sort("tx_id").select(pl.col("tx_id").cast(pl.Int64), pl.col("day").cast(pl.Int64),
                                                      "from_bank", "to_bank", pl.col("is_laundering").cast(pl.Int64))
    rec("평가 모듈(bank_view)이 원본에서 따로 만든 후보와 tx_id · 날짜 · 은행 · 라벨이 모두 같음", same.equals(mine),
        {"rows": mine.height})
    dup = int(F["tx_id"].is_duplicated().sum())
    non = F.filter((pl.col("from_bank") != BANK) & (pl.col("to_bank") != BANK)).height
    rec("tx_id 중복 0 · 은행 비관여 거래 0 · day 0~7", dup == 0 and non == 0 and F["day"].min() == 0 and F["day"].max() == 7,
        {"dup": dup, "비관여": non})
    rec("정수 ID 로 걸렀을 때 섞이는 다른 은행 거래가 들어 있지 않음", cand.height == F.height,
        {"정수로 거르면 더 들어올 거래(day 0~7)": mix})
    banned = {"is_laundering", "pattern_id", "pattern_type", "group_id", "split", "src", "dst"} & set(F.columns)
    rec("특성 파일에 라벨 · 패턴 · 계좌 번호 열 없음", not banned, sorted(banned))
    ids = [pl.read_parquet(out / f)["tx_id"].to_list() for f in ("labels.parquet", "edges.parquet")]
    rec("labels · edges 의 tx_id 순서가 features 와 같음", all(i == F["tx_id"].to_list() for i in ids), {})
    bad = [n for n, r in man["files"].items() if sha256_file(out / n) != r["sha256"]]
    rec("파일 SHA256 = manifest", not bad, bad)
    return cand, n_raw


def check_env_b(F, G, base, own, tvoc, n_raw):
    d = PROC
    lab = pl.read_parquet(d / "env_B_bank70/labels.parquet").filter(pl.col("day") <= 7).sort("tx_id")
    rec("중복 제거: 공통 base 는 원본 전 행을 그대로 쓰고(중복 제거 없음) 070 행 집합도 같음",
        pl.scan_parquet(d / "base.parquet").select(pl.len()).collect().item() == n_raw
        and lab["tx_id"].to_list() == F["tx_id"].to_list(), {"raw_rows": n_raw, "070_rows_day0_7": lab.height,
        "070_완전_동일_행": int(base.select("timestamp", "from_bank", "from_account", "to_bank", "to_account", "amount_paid",
                                         "amount_received", "payment_format").is_duplicated().sum())})
    E = lab.select("tx_id")
    for g in ("tx", "src", "dst", "pair", "snap", "static"):
        E = E.join(pl.scan_parquet(d / f"env_B_bank70/f_{g}.parquet").filter(
            pl.col("tx_id").is_in(lab["tx_id"].implode())).collect(), on="tx_id", how="left", maintain_order="left")
    meta = json.loads((d / "meta.json").read_text("utf-8"))
    allc = G["basic"] + G["hist"] + G["rel"]
    miss = sorted(set(allc) ^ (set(E.columns) - {"tx_id"}))
    rec("env_B_bank70 과 특성 열 이름이 같음(관측 표시 열 제외)", not miss, {"n": len(allc), "diff": miss})

    # (1) 범주 코드: 사전이 달라 코드는 다르고 뜻(문자열)은 같아야 함
    nt = pl.read_parquet(d / "nodes.parquet")["entity_type"].drop_nulls().unique().sort().to_list()
    old_v = {"payment_format_code": meta["category_vocab"]["payment_format"],
             "payment_currency_code": meta["category_vocab"]["payment_currency"],
             "receiving_currency_code": meta["category_vocab"]["receiving_currency"], "src_entity_type": nt, "dst_entity_type": nt}
    new_v = {"payment_format_code": G["category_vocab"]["payment_format"],
             "payment_currency_code": G["category_vocab"]["payment_currency"],
             "receiving_currency_code": G["category_vocab"]["receiving_currency"], "src_entity_type": tvoc, "dst_entity_type": tvoc}
    dec = lambda s, v: s.replace_strict({i: x for i, x in enumerate(v)}, default="미지", return_dtype=pl.String)  # noqa: E731
    cat = {c: int((dec(F[c], new_v[c]) != dec(E[c], old_v[c])).sum()) for c in new_v}
    rec("범주 열의 뜻이 env_B 와 같음(코드 번호만 다름)", not any(cat.values()), cat)

    # (2) 값: 0 채움 정의로 되돌리면 금액에서 나온 열만 다르고, 그 차이는 환율 적합 범위에서 나와야 함
    num = [c for c in allc if c not in new_v]
    bad = diff_cols(B.to_env_b_definition(F), E, num)
    amt = {c for c in num if "amt" in c and c != "amt_is_integer"}
    rec("env_B 와 다른 열은 환율이 들어가는 금액 열뿐", set(bad) <= amt,
        {"다른 열": {k: v for k, v in sorted(bad.items())}, "같은 열 수": len(num) - len(bad)})
    # (3) 환율만 env_B 값으로 바꿔 다시 만들면 모든 열이 같아야 함(= 차이의 원인이 환율 적합 범위뿐)
    old_fx = pl.DataFrame(meta["fx_rates_train"])
    b2 = base.drop("amount_paid_usd", "amount_received_usd")
    from whiteeye.features.fx import add_usd_amounts
    f2 = B.build_features(add_usd_amounts(b2.lazy(), old_fx).collect(), "070", own, tvoc, hide_unseen=False)
    rec("환율만 9/1~6 적합값으로 바꾸면 env_B 와 전 열 일치", not (bad2 := diff_cols(f2, E, num)), bad2)


def check_future(tx, nodes, rates, vocab, F, own_raw, tvoc):
    rng = np.random.default_rng(1212)
    allc = [c for c in F.columns if c not in B.META]
    for label, T in (("day 2 12:00", 2 * 1440 + 720), ("day 4 09:30", 4 * 1440 + 570), ("day 6 15:07", 6 * 1440 + 907)):
        past = tx.filter(pl.col("t") < T)
        fut = tx.filter(pl.col("t") >= T)
        # 미래 거래의 받는 계좌 · 금액을 섞고 절반을 지움
        p = rng.permutation(fut.height)
        fx = fut.with_columns(pl.Series("to_account", fut["to_account"].to_numpy()[p]), pl.Series("to_bank", fut["to_bank"].to_numpy()[p]),
                              (pl.col("amount_paid") * 37).alias("amount_paid")).filter(
            (pl.col("tx_id") % 2 == 0) & ((pl.col("from_bank") == BANK) | (pl.col("to_bank") == BANK)))
        ref = F.filter(pl.col("t") < T)
        for kind, data in (("미래 절단", past), ("미래 변조", pl.concat([past, fx]).sort("tx_id"))):
            nd = B.build_nodes(data, BANK)
            own = nd.join(own_raw, on=["bank", "account"], how="inner").select("node", "entity_type")
            voc = B.fit_vocab(data) if T >= 5 * 1440 else vocab
            f = B.build_features(B.build_base(data, nd, rates, voc), BANK, own, tvoc).filter(pl.col("t") < T)
            bad = diff_cols(f, ref, allc, rtol=0, atol=0) if f["tx_id"].equals(ref["tx_id"]) else {"tx_id": "다름"}
            rec(f"{kind} {label}: 이전 거래 특성 완전 동일", not bad, {"rows": ref.height, "cols": len(allc), "diff": bad})


def direct_check(F, rates, n=60):
    """원본 CSV 를 표준 csv 모듈로 다시 읽어 순수 Python 으로 계산 → 파이프라인과 독립된 대조."""
    rate = {r["currency"]: r["usd_per_unit"] for r in rates.to_dicts()}
    day0 = dt.datetime(2022, 9, 1)
    rows, cache = [], {}
    with open(CSV, encoding="utf-8") as fh:
        rd = csv.reader(fh); next(rd)
        for i, r in enumerate(rd):
            if r[1] != BANK and r[3] != BANK:
                continue
            if r[0] not in cache:
                cache[r[0]] = int((dt.datetime.strptime(r[0], "%Y/%m/%d %H:%M") - day0).total_seconds() // 60)
            t = cache[r[0]]
            if t < 8 * 1440:
                rows.append((i, t, (r[1], r[2]), (r[3], r[4]), float(np.float32(float(r[7]) * rate[r[8]]))))
    byid = {r[0]: r for r in rows}
    f = F.filter(pl.col("day") >= 1)
    inc = f.filter(pl.col("direction_wrt_bank") == 2).sample(12, seed=7)
    out = f.filter(pl.col("direction_wrt_bank") == 1).sample(n - 24, seed=7)
    # 같은 쌍의 이력이 많은 거래도 포함(빈 이력만 뽑히지 않게)
    rep = f.filter(pl.col("pair_cnt") >= 3).sample(12, seed=7)
    S = pl.concat([inc, out, rep]).unique("tx_id")
    worst, ncmp, bad = 0.0, 0, []
    snaps = {}

    def snap(d):
        if d not in snaps:
            o, i_, ow, iw, und = (defaultdict(set), defaultdict(set), defaultdict(int), defaultdict(int), defaultdict(set))
            for _, t, s, q, _a in rows:
                if t < d * 1440:
                    o[s].add(q); i_[q].add(s); ow[s] += 1; iw[q] += 1; und[s].add(q); und[q].add(s)
            comp = {}
            for v in und:
                if v in comp:
                    continue
                st, mem = [v], {v}
                while st:
                    for w in und[st.pop()]:
                        if w not in mem:
                            mem.add(w); st.append(w)
                for m in mem:
                    comp[m] = len(mem)
            snaps[d] = (o, i_, ow, iw, und, comp)
        return snaps[d]

    for r in S.to_dicts():
        i, t, s, q, a = byid[r["tx_id"]]
        exp = {}
        for w, k in (("src", s), ("dst", q)):
            foreign = k[0] != BANK
            ev = {"out": [x for x in rows if x[2] == k and x[1] < t], "in": [x for x in rows if x[3] == k and x[1] < t]}
            main = "out" if w == "src" else "in"
            for role in ("out", "in"):
                e = ev[role]
                exp[f"{w}_{role}_cnt"] = len(e); exp[f"{w}_{role}_amt_sum"] = sum(x[4] for x in e)
                exp[f"{w}_{role}_amt_mean"] = sum(x[4] for x in e) / len(e) if e else None
                exp[f"{w}_{role}_dt_last"] = t - max(x[1] for x in e) if e else None
                for win in ((60, 1440, 10080) if role == main else (1440,)):
                    exp[f"{w}_{role}_cnt_{win}m"] = sum(x[1] >= t - win for x in e)
                exp[f"{w}_{role}_amt_1440m"] = sum(x[4] for x in e if x[1] >= t - 1440)
                exp[f"{w}_{role}_uniq"] = len({x[3 if role == "out" else 2] for x in e})
            al = ev["out"] + ev["in"]
            exp[f"{w}_any_cnt"] = len(al); exp[f"{w}_is_new"] = int(not al)
            exp[f"{w}_dt_last_any"] = t - max(x[1] for x in al) if al else None
            exp[f"{w}_age"] = t - min(x[1] for x in al) if al else None
            c = len(ev[main])
            exp[B.ratio_col(w)] = (exp[f"{w}_{main}_cnt_1440m"] / (c / max(exp[f"{w}_age"] / 1440, 1.0))) if c else None
            mu = exp[f"{w}_{main}_amt_mean"]
            exp[f"amt_vs_{w}_{main}_mean_log"] = math.log(a + 1) - math.log(mu + 1) if c else None
            o, in_, ow, iw, und, comp = snap(r["day"])
            seen = k in und
            sn = {"in_deg": len(in_.get(k, ())), "out_deg": len(o.get(k, ())), "in_w": iw.get(k, 0), "out_w": ow.get(k, 0),
                  "wcc_size": comp.get(k, 0), "recip_ratio": (len(o[k] & in_[k]) / len(o[k])) if k in o else 0.0,
                  "nbr_mean_deg": (sum(len(und[v]) for v in und[k]) / len(und[k])) if seen else 0.0}
            for c2, v in sn.items():
                exp[f"snap_{w}_{c2}"] = v
            exp[f"{w}_snap_seen"] = int(seen); exp[f"{w}_full_view"] = int(not foreign)
            if foreign:                              # 070 이 못 본 0 → None
                for c2 in list(exp):
                    if (c2.startswith(f"{w}_") or c2.startswith(f"snap_{w}_")) and exp[c2] == 0 and not c2.endswith(
                            ("is_new", "_seen", "_view", "dt_last", "dt_last_any", "age", "amt_mean", "recip_ratio")):
                        exp[c2] = None
                if not seen:
                    exp[f"snap_{w}_recip_ratio"] = None
        pe = [x for x in rows if x[2] == s and x[3] == q and x[1] < t]
        exp["pair_cnt"] = len(pe); exp["pair_dt_last"] = t - max(x[1] for x in pe) if pe else None
        exp["pair_rev_cnt"] = sum(x[2] == q and x[3] == s and x[1] < t for x in rows)
        exp["log_amt_paid_usd"] = math.log(a + 1); exp["hour"] = t // 60 % 24; exp["weekday"] = (3 + t // 1440) % 7 + 1
        for c, v in exp.items():
            g = r[c]; ncmp += 1
            if (v is None) != (g is None):
                bad.append([r["tx_id"], c, v, g]); continue
            if v is None:
                continue
            # 24시간 금액은 float32 누적합의 차(공통 정의)라 오차가 누적합 크기에 비례한다 → 누적합 기준으로 잰다
            ref = abs(exp[c.replace("_amt_1440m", "_amt_sum")] or 0) if c.endswith("_amt_1440m") else 0.0
            e = abs(v - g) / max(1.0, abs(v), ref); worst = max(worst, e)
            if e > 2e-4:
                bad.append([r["tx_id"], c, v, g])
    rec(f"무작위 거래 {S.height}건 원본 직접 계산 대조(PageRank 2열 제외)", not bad,
        {"비교한 값": ncmp, "열": len(exp), "최대 상대오차": worst, "불일치": bad[:10],
         "방향 2(받는 거래)": inc.height, "반복 쌍 거래": rep.height})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="070")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--processed", type=Path)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()
    global BANK, CSV, PROC
    BANK, a.data = a.bank, a.data or ROOT / f"outputs/wk1212_{a.bank}A"
    CSV, PROC = (a.raw or data_path("raw")) / "HI-Small_Trans.csv", a.processed or processed_dir()
    man = json.loads((a.data / "manifest.json").read_text("utf-8"))
    G = json.loads((a.data / "feature_groups.json").read_text("utf-8"))
    F, L = pl.read_parquet(a.data / "features.parquet"), pl.read_parquet(a.data / "labels.parquet")
    _, n_raw = check_basic(F, L, man, a.data)
    tx = B.load_bank_raw(CSV, BANK)
    nodes = pl.read_parquet(a.data / "nodes.parquet")
    rates, vocab = pl.DataFrame(man["fx_rates"]), {k: v for k, v in G["category_vocab"].items() if k in B.CATS}
    own_raw = nodes.filter(pl.col("is_own") == 1).select("bank", "account", pl.col("entity_type_own_only").alias("entity_type"))
    own = nodes.filter(pl.col("is_own") == 1).select("node", pl.col("entity_type_own_only").alias("entity_type"))
    tvoc = G["category_vocab"]["entity_type"]
    base = B.build_base(tx, nodes.select("node", "bank", "account", "is_own"), rates, vocab)
    if BANK == "070" and (PROC / "env_B_bank70").exists():
        check_env_b(F, G, base, own, tvoc, n_raw)
    else:
        print("건너뜀 env_B 대조 — 같은 문자열 기준의 기존 특성이 없음(env_B_bank12 는 0012 가 섞인 정수 기준)")
    check_future(tx, nodes, rates, vocab, F, own_raw, tvoc)
    direct_check(F, rates)
    ok = all(r["ok"] for r in RES)
    if a.report:
        a.report.write_text(json.dumps({"data_version": man["data_version"], "all_ok": ok, "checks": RES},
                                       ensure_ascii=False, indent=1, default=str), "utf-8")
    print("전체", "통과" if ok else "실패")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
