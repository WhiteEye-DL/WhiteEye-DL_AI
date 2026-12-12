"""070 A(은행 고정 시야) 임시 데이터 생성 — status=preliminary. 공식 070 전처리(전종문 담당)가 아니다.

사용: PYTHONPATH=src python scripts/bank070/build_070a.py [--out outputs/wk1212_070A]
출력: features · labels · edges · nodes.parquet, feature_groups · scaler_day1_4 · manifest.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.data import bank070 as B  # noqa: E402
from whiteeye.data.prepare import FIT_DAYS  # noqa: E402
from whiteeye.features.scaling import TrainOnlyScaler  # noqa: E402
from whiteeye.utils import sha256_file, sha256_obj  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RAW = Path("C:/Users/campus4D051/Desktop/yang/DLProject/data/raw/ibm_amlworld")
CODE = ["src/whiteeye/data/bank070.py", "src/whiteeye/features/history.py", "src/whiteeye/features/fx.py",
        "src/whiteeye/graph/snapshot.py", "scripts/bank070/build_070a.py"]
SEG = {"history": [0], "train": [1, 2, 3, 4], "inner_val": [5], "eval": [6, 7]}


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, encoding="utf-8").stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--bank", default="070")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/wk1212_070A")
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        sys.exit(f"이미 결과가 있음(덮어쓰지 않음): {a.out}")
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    trans, accs = a.raw / "HI-Small_Trans.csv", a.raw / "HI-Small_accounts.csv"

    tx = B.load_bank_raw(trans, a.bank)
    print(f"거른 거래 {tx.height:,} ({time.time() - t0:.0f}s)", flush=True)
    rates, vocab = B.fit_fx_all_banks(trans), B.fit_vocab(tx)
    nodes = B.build_nodes(tx, a.bank)
    own = B.own_entity_types(accs, a.bank, nodes)
    tvoc = sorted(own["entity_type"].drop_nulls().unique().to_list())
    base = B.build_base(tx, nodes, rates, vocab)
    feats = B.build_features(base, a.bank, own, tvoc)
    print(f"특성 {feats.width}열 ({time.time() - t0:.0f}s)", flush=True)

    g = B.feature_groups(feats.columns)
    fit = feats.filter(pl.col("day").is_between(*FIT_DAYS))
    allc = g["basic"] + g["hist"] + g["rel"] + g["mask"]
    sc = TrainOnlyScaler().fit(B.to_matrix(fit, allc))
    const = [c for c in allc if fit[c].n_unique() == 1]
    card = {"payment_format_code": len(vocab["payment_format"]), "payment_currency_code": len(vocab["payment_currency"]),
            "receiving_currency_code": len(vocab["receiving_currency"]), "src_entity_type": len(tvoc),
            "dst_entity_type": len(tvoc), "direction_wrt_bank": 3}
    z = B.zero_means_unseen(feats.columns)
    groups = {**g, "categorical": {c: {"n_known": n, "unknown_code": -1} for c, n in card.items()},
              "category_vocab": {**vocab, "entity_type": tvoc,
                                 "direction_wrt_bank": ["0 내부", "1 070→타행", "2 타행→070"]},
              "constant_on_fit_days": const,
              "null_means_unseen_by_070": {"src": z["src"] + [B.ratio_col("src")], "dst": z["dst"] + [B.ratio_col("dst")]},
              "meta": B.META,
              "note": "hist · rel 은 누적이 아니라 각 묶음 고유 열이다. relhist = basic + hist + rel. mask 는 관측 여부 표시."}

    files = {"features.parquet": feats, "labels.parquet": base.select("tx_id", "is_laundering"),
             "edges.parquet": base.select("tx_id", "day", "t", "src", "dst", "payment_format_code", "payment_currency_code",
                                          pl.Series("log_amt_paid_usd", feats["log_amt_paid_usd"]),
                                          pl.Series("direction_wrt_bank", feats["direction_wrt_bank"])),
             "nodes.parquet": nodes.join(own.rename({"entity_type": "entity_type_own_only"}), on="node", how="left",
                                         maintain_order="left")}
    for n, df in files.items():
        df.write_parquet(a.out / n)
    (a.out / "feature_groups.json").write_text(json.dumps(groups, ensure_ascii=False, indent=1), "utf-8")
    (a.out / "scaler_day1_4.json").write_text(json.dumps(
        {"method": "sign(x)*log1p(|x|) → 중앙값 대체 → 표준화", "fit_days": list(FIT_DAYS), "n_fit_rows": fit.height,
         "columns": allc, "median": sc.median_.tolist(), "mean": sc.mean_.tolist(), "std": sc.std_.tolist()},
        ensure_ascii=False, indent=1), "utf-8")

    cnt = {k: {"rows": int(m.height), "positives": int(m["is_laundering"].sum())} for k, v in SEG.items()
           if (m := base.filter(pl.col("day").is_in(v))) is not None}
    cnt["daily"] = {int(d): [int(n), int(p)] for d, n, p in base.group_by("day").agg(
        pl.len(), pl.col("is_laundering").sum()).sort("day").rows()}
    raw_sha = {p.name: sha256_file(p) for p in (trans, accs)}
    cfg = {"bank": a.bank, "days": [0, B.LAST_DAY], "fit_days": list(FIT_DAYS), "n_nodes_fixed": B.N_NODES_FIXED,
           "vocab": vocab, "fx": rates.to_dicts()}
    code = {c: sha256_file(ROOT / c) for c in CODE}
    ver = f"HI-Small-070A-wk1212-{sha256_obj({'raw': raw_sha, 'cfg': cfg, 'code': code})[:8]}"
    man = {"data_version": ver, "status": "preliminary", "bank_id": a.bank, "scenario": "A",
           "observation_scope": "bank_involved",
           "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "not_official": "공식 070 전처리(전종문 담당)가 아닌 임시 검증용",
           "split": SEG, "split_version": "common_v1", "counts": cnt, "n_accounts": nodes.height,
           "n_own_accounts": int(nodes["is_own"].sum()), "fit_scope": {
               "fit_days": list(FIT_DAYS), "category_vocab": "070 관여 거래", "scaler": "070 관여 거래",
               "fx": "전체 은행 교차통화 거래의 통화별 상수 15개(070 교차통화 거래 0건이라 070 만으로 적합 불가)"},
           "fx_rates": rates.to_dicts(), "dedup": "하지 않음(공통 파이프라인과 같음)",
           "raw_sha256": raw_sha, "code_sha256": code,
           "git": {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                   "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))},
           "command": "PYTHONPATH=src python scripts/bank070/build_070a.py",
           "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
                     for p in sorted(a.out.iterdir()) if p.name != "manifest.json"}}
    (a.out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps({"data_version": ver, "counts": cnt, "groups": {k: len(v) for k, v in g.items()},
                      "constant": const, "entity": tvoc, "sec": round(time.time() - t0)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
