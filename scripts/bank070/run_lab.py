"""원인 분석 실험 실행 — 9/4 · 9/5 · 9/6 시간 순서 검증만 쓴다(9/7~8 은 읽지 않음).

  python scripts/bank070/run_lab.py --config configs/dl_lab.yaml --data <wk1212_012A> [...] --out <폴더> --groups fair [...]
      [--only 이름 ...] [--seeds 42 43] [--folds 5] [--device cuda]
결과: <out>/<data_version>/<이름>/s<시드>_d<검증일>.json · .parquet(점수). 끝난 실행은 같은 설정이면 건너뛰고, 설정이 다르면 멈춘다.
요약: <out>/summary_<은행>.csv. 시드마다 세 검증일 AP 를 구하고, 이웃한 조건과 짝지어 비교한다.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.dl070 import lab as L  # noqa: E402
from whiteeye.evaluate import ap_auc  # noqa: E402
from whiteeye.utils import sha256_obj  # noqa: E402


def jobs_of(cfg, a):
    for g in a.groups or cfg["groups"]:
        for n, sp in cfg["groups"][g].items():
            if a.only and n not in a.only:
                continue
            sp = dict(sp or {})
            base = dict(cfg["presets"][sp.pop("preset")]) if "preset" in sp else {}
            yield g, n, {**cfg.get("defaults", {}), **base, **sp}


LATER = ("edge", "drop", "xform", "relinj", "hist")        # 실험 도중에 추가한 설정. 기본값이면 이 설정이 없던 때의 지문도 같은 실행으로 본다


def signatures(c, seed, day, data_version):
    full = {**L.BASE, **c}
    out = [full]
    for i in range(len(LATER)):              # 설정이 하나씩 추가된 순서대로, 그 시점의 지문을 만든다
        if all(full[k] == L.BASE[k] for k in LATER[i:]):
            out.append({k: v for k, v in full.items() if k not in LATER[i:]})
    return [sha256_obj({"c": x, "seed": seed, "day": day, "data": data_version})[:12] for x in out]


def summarize(root: Path, bank: str, out: Path):
    rows = [json.loads(p.read_text("utf-8")) for p in root.glob("*/s*_d*.json")]
    if not rows:
        return None
    d = pl.DataFrame([{k: r[k] for k in ("group", "name", "seed", "val_day", "n_pos_val", "ap", "ap_last", "ap_best", "best_step", "train_ap", "sec")} for r in rows])
    full = d["val_day"].n_unique()
    per = d.group_by("group", "name", "seed").agg(pl.len().alias("folds"), pl.col("ap").mean(), pl.col("ap_best").mean(), pl.col("train_ap").mean(),
                                                 *[pl.col("ap").filter(pl.col("val_day") == k).first().alias(f"d{k}") for k in (3, 4, 5)])
    s = (per.filter(pl.col("folds") == full).group_by("group", "name")
         .agg(pl.len().alias("seeds"), pl.col("ap").mean().alias("ap_mean"), pl.col("ap").min().alias("ap_min"), pl.col("ap").max().alias("ap_max"),
              pl.col("d3", "d4", "d5").mean(), pl.col("ap_best").mean(), pl.col("train_ap").mean()).sort("group", "name"))
    s.write_csv(out / f"summary_{bank}.csv")
    d.sort("group", "name", "seed", "val_day").write_csv(out / f"runs_{bank}.csv")
    return s


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs/dl_lab.yaml"))
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--groups", nargs="*")
    p.add_argument("--only", nargs="*")
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--folds", type=int, nargs="*", default=[3, 4, 5])
    p.add_argument("--set", nargs="*", default=[], help="시험용, 예: steps=20")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--summary", action="store_true", help="학습 없이 요약만")
    p.add_argument("--no-count-check", action="store_true")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load(Path(a.config).read_text("utf-8"))
    extra = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    out, fail, t0 = Path(a.out), 0, time.time()
    for data in a.data:
        D = L.load(data, not a.no_count_check)
        root, cache = out / D.data_version, {}
        todo = [(g, n, {**c, **extra}, s, f) for g, n, c in jobs_of(cfg, a) for s in (a.seeds or cfg["seeds"][D.bank]) for f in a.folds]
        new = 0
        for g, n, c, s, f in ([] if a.summary else todo):
            fp = root / n / f"s{s}_d{f}.json"
            sig, *old = signatures(c, s, f, D.data_version)
            if fp.exists():
                if json.loads(fp.read_text("utf-8"))["signature"] not in (sig, *old):
                    raise SystemExit(f"{fp}: 다른 설정의 결과가 이미 있음. 이름을 바꾸세요")
                continue
            try:
                r, sc, hist = L.run_fold(D, c, f, s, a.device, cache, diag=s == cfg["seeds"][D.bank][0])
            except Exception as e:  # noqa: BLE001  실패를 남기고 다음으로
                fail += 1
                print(f"!! {D.bank} {n} s{s} d{f} 실패: {e}", flush=True)
                (root / "_failed").mkdir(parents=True, exist_ok=True)
                (root / "_failed" / f"{n}_s{s}_d{f}.txt").write_text(traceback.format_exc(), "utf-8")
                torch.cuda.empty_cache()
                continue
            fp.parent.mkdir(parents=True, exist_ok=True)
            pl.DataFrame({"tx_id": sc["tx_id"], "score": sc["score"]}).write_parquet(fp.with_suffix(".parquet"))
            fp.write_text(json.dumps({**r, "group": g, "name": n, "bank": D.bank, "data_version": D.data_version, "signature": sig,
                                      "config": c, "commit": commit, "device": a.device, "history": hist}, ensure_ascii=False), "utf-8")
            new += 1
            print(f"{D.bank} {n} s{s} d{f}: AP {r['ap']:.4f} (최고 {r['ap_best']:.4f}@{r['best_step']}) 학습 {r['train_ap']:.3f} {r['sec']}초", flush=True)
        s = summarize(root, D.bank, out) if root.exists() else None
        base = {f: float((D.y[D.day == f] == 1).mean()) for f in a.folds}
        print(f"== 은행 {D.bank}: 새로 {new}, 양성 비율 {({k: round(v, 5) for k, v in base.items()})}, 누적 {(time.time() - t0) / 60:.1f}분")
        if s is not None:
            with pl.Config(tbl_rows=200, tbl_cols=20, tbl_width_chars=200, fmt_str_lengths=40, float_precision=4):
                print(s)
        del D, cache
    print(f"끝: 실패 {fail}, {(time.time() - t0) / 60:.1f}분", flush=True)
    return int(fail > 0)


if __name__ == "__main__":
    raise SystemExit(main())
