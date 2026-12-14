"""은행 고정 시야 A 임시 데이터 생성 — status=preliminary. 공식 070 전처리(전종문 담당)가 아니다.

사용: PYTHONPATH=src python scripts/bank070/build_070a.py --bank 070 [--raw <원본 폴더>] [--out <출력 폴더>]
  --raw  HI-Small_Trans.csv 가 있는 폴더. 생략하면 공통 경로 설정(WHITEEYE_SOURCE_ROOT · configs/paths.local.yaml)의 raw.
         HI-Small_accounts.csv 가 같이 있으면 자기 계좌 법인 유형을 채우고, 없으면 -1(모름)로 둔다.
  --out  기본 outputs/wk1212_<은행>A. 이미 파일이 있으면 멈춘다(덮어쓰지 않음).
은행은 원본 문자열 그대로 준다(012 와 0012 는 다른 은행). 필요한 패키지: polars, numpy, scipy, scikit-learn, pyyaml.
출력: features · labels · edges · nodes.parquet, feature_groups · scaler_day1_4 · manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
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
from whiteeye.utils import data_path, sha256_file, sha256_obj  # noqa: E402

CODE = ["src/whiteeye/data/bank070.py", "src/whiteeye/features/history.py", "src/whiteeye/features/fx.py",
        "src/whiteeye/graph/snapshot.py", "scripts/bank070/build_070a.py"]
SEG = {"history": [0], "train": [1, 2, 3, 4], "inner_val": [5], "eval": [6, 7]}


def git(*a):
    try:
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, encoding="utf-8").stdout.strip()
    except OSError:
        return ""


def code_hash(rel: str) -> str:
    """줄바꿈(CRLF/LF) 차이를 없앤 코드 해시 — Windows 와 Colab 에서 같은 값."""
    return hashlib.sha256((ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def content_hash(feats: pl.DataFrame, labels: pl.DataFrame) -> str:
    """금액 열을 뺀 특성 + 라벨의 값 해시. parquet 기록 방식 · 환율 끝자리와 무관하게 환경 간 재현을 확인한다."""
    h = hashlib.sha256()
    for c in feats.columns:
        if "amt" in c or c in ("from_bank", "to_bank"):
            continue
        h.update(c.encode())
        h.update(feats[c].cast(pl.Float64).fill_null(-999.0).to_numpy().round(4).astype("<f4").tobytes())
    h.update(labels["is_laundering"].cast(pl.Int8).to_numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, help="HI-Small_Trans.csv 가 있는 폴더")
    ap.add_argument("--bank", default="070", help="원본 은행 문자열(앞자리 0 포함)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--fit-days", type=int, nargs=2, default=list(FIT_DAYS), metavar=("처음", "끝"),
                    help="환율 · 범주 목록을 적합할 날(day 번호). 검증일을 여러 날로 나눌 때는 첫 검증일보다 앞선 날만 준다")
    a = ap.parse_args()
    fit_days = tuple(a.fit_days)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.raw, a.out = a.raw or data_path("raw"), a.out or ROOT / f"outputs/wk1212_{a.bank}A"
    if a.out.exists() and any(a.out.iterdir()):
        sys.exit(f"이미 결과가 있음(덮어쓰지 않음): {a.out}")
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    trans, accs = a.raw / "HI-Small_Trans.csv", a.raw / "HI-Small_accounts.csv"

    tx = B.load_bank_raw(trans, a.bank)
    if not tx.height:
        sys.exit(f"은행 {a.bank!r} 거래가 없음 — 원본 문자열(앞자리 0 포함)인지 확인")
    print(f"거른 거래 {tx.height:,} ({time.time() - t0:.0f}s)", flush=True)
    rates, vocab = B.fit_fx_all_banks(trans, fit_days), B.fit_vocab(tx, fit_days)
    nodes = B.build_nodes(tx, a.bank)
    if accs.exists():
        own = B.own_entity_types(accs, a.bank, nodes)
    else:
        print("주의: accounts.csv 가 없어 자기 계좌 법인 유형을 -1 로 둠", flush=True)
        own = nodes.filter(pl.col("is_own") == 1).select("node", pl.lit(None, pl.String).alias("entity_type"))
    tvoc = sorted(own["entity_type"].drop_nulls().unique().to_list())
    base = B.build_base(tx, nodes, rates, vocab)
    feats = B.build_features(base, a.bank, own, tvoc)
    print(f"특성 {feats.width}열 ({time.time() - t0:.0f}s)", flush=True)

    n_cross = int(tx.filter(pl.col("day").is_between(*fit_days) & (pl.col("payment_currency") != pl.col("receiving_currency"))).height)
    g = B.feature_groups(feats.columns)
    fit = feats.filter(pl.col("day").is_between(*fit_days))
    allc = g["basic"] + g["hist"] + g["rel"] + g["mask"]
    sc = TrainOnlyScaler().fit(B.to_matrix(fit, allc))
    const = [c for c in allc if fit[c].n_unique() == 1]
    card = {"payment_format_code": len(vocab["payment_format"]), "payment_currency_code": len(vocab["payment_currency"]),
            "receiving_currency_code": len(vocab["receiving_currency"]), "src_entity_type": len(tvoc),
            "dst_entity_type": len(tvoc), "direction_wrt_bank": 3}
    z = B.zero_means_unseen(feats.columns)
    groups = {**g, "categorical": {c: {"n_known": n, "unknown_code": -1} for c, n in card.items()},
              "category_vocab": {**vocab, "entity_type": tvoc,
                                 "direction_wrt_bank": ["0 내부", f"1 {a.bank}→타행", f"2 타행→{a.bank}"]},
              "constant_on_fit_days": const,
              "null_means_unseen_by_bank": {"src": z["src"] + [B.ratio_col("src")], "dst": z["dst"] + [B.ratio_col("dst")]},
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
        {"method": "sign(x)*log1p(|x|) → 중앙값 대체 → 표준화", "fit_days": list(fit_days), "n_fit_rows": fit.height,
         "columns": allc, "median": sc.median_.tolist(), "mean": sc.mean_.tolist(), "std": sc.std_.tolist()},
        ensure_ascii=False, indent=1), "utf-8")

    cnt = {k: {"rows": int(m.height), "positives": int(m["is_laundering"].sum())} for k, v in SEG.items()
           if (m := base.filter(pl.col("day").is_in(v))) is not None}
    cnt["daily"] = {int(d): [int(n), int(p)] for d, n, p in base.group_by("day").agg(
        pl.len(), pl.col("is_laundering").sum()).sort("day").rows()}
    raw_sha = {p.name: sha256_file(p) for p in (trans, accs) if p.exists()}
    cfg = {"bank": a.bank, "days": [0, B.LAST_DAY], "fit_days": list(fit_days), "n_nodes_fixed": B.N_NODES_FIXED,
           "vocab": vocab, "fx": {r["currency"]: float(f"{r['usd_per_unit']:.8g}") for r in rates.to_dicts()}}
    code = {c: code_hash(c) for c in CODE}
    ver = f"HI-Small-{a.bank}A-wk1212-{sha256_obj({'raw': raw_sha, 'cfg': cfg, 'code': code})[:8]}"
    man = {"data_version": ver, "status": "preliminary", "bank_id": a.bank, "scenario": "A",
           "observation_scope": "bank_involved",
           "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "not_official": "공식 전처리가 아닌 임시 검증용",
           "split": SEG, "split_version": "common_v1", "counts": cnt, "n_accounts": nodes.height,
           "n_own_accounts": int(nodes["is_own"].sum()), "fit_scope": {
               "fit_days": list(fit_days), "category_vocab": f"{a.bank} 관여 거래", "scaler": f"{a.bank} 관여 거래",
               "fx": f"전체 은행 교차통화 거래의 통화별 상수 {rates.height}개({a.bank} 관여 교차통화 거래: 학습일 {n_cross}건)"},
           "fx_rates": rates.to_dicts(), "dedup": "하지 않음(공통 파이프라인과 같음)",
           "content_hash_no_amount": content_hash(feats, files["labels.parquet"]), "polars": pl.__version__,
           "raw_sha256": raw_sha, "code_sha256": code,
           "git": {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                   "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))},
           "command": f"PYTHONPATH=src python scripts/bank070/build_070a.py --bank {a.bank} --fit-days {fit_days[0]} {fit_days[1]}",
           "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
                     for p in sorted(a.out.iterdir()) if p.name != "manifest.json"}}
    (a.out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps({"data_version": ver, "counts": cnt, "groups": {k: len(v) for k, v in g.items()},
                      "constant": const, "entity": tvoc, "sec": round(time.time() - t0)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
