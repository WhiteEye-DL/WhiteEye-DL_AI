"""검증일마다 적합 범위가 다른 두 입력의 결과를 합쳐 E13 · E14b · E04 · E16 을 요약한다. 다시 학습하지 않고 저장된 결과만 읽는다.

  PYTHONPATH=src python scripts/bank070/merge_fit.py --out <L01_lab> --fit-data <9/2~3 으로 적합한 012 폴더> --base-data <wk1212_012A>
- 9/4 · 9/5 = --fit-data 의 data_version 결과, 9/6 = --base-data 의 data_version 결과. 환율 · 범주 목록이 검증일보다 앞선 날만 쓴 조합이다.
- 예전 입력으로 낸 9/4 · 9/5 결과는 읽지 않는다. 원래 결과 폴더는 고치지 않는다.
- 판정은 이미 정한 코드를 그대로 부른다: E14b = split14_lab.py, 나머지 = compare_lab.py(공통 기준 · 묶음 안 Holm).
  시드 5개 × 세 날이 다 없으면 '미완'으로 적고 판정하지 않는다. 묶음에서 빠진 짝이 있으면 Holm 값은 중간값이다.
- 출력: <out>/merged_fit/{split14_012.json, pairs_012.csv, merge_fit.json}. 같은 명령을 다시 실행하면 새로 만든다.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]
import compare_lab  # noqa: E402
import split14_lab  # noqa: E402
from whiteeye.dl070.data import load_bank070  # noqa: E402

FAMILIES = ("E13a_무증강", "E13b_생성품질", "E13c_대조", "E04_시간범위", "E04_참고", "E16_PNA", "N02_그래프")
NEED = 5


def collect(out, names, fit, base):
    """두 버전의 결과를 한 폴더에 모은다. 반환: {이름: 모은 실행 수}, 문제 목록."""
    ids = {d: base.tx_id[base.day == d] for d in (3, 4, 5)}
    for d in (3, 4, 5):
        if not np.array_equal(fit.tx_id[fit.day == d], ids[d]) or not np.array_equal(fit.y[fit.day == d], base.y[base.day == d]):
            raise SystemExit(f"두 입력의 9/{d + 1} 거래나 라벨이 다름")
    dst, n = out / "merged_fit" / base.data_version, {}
    shutil.rmtree(dst, ignore_errors=True)
    for name in names:
        conf = None
        for d in (3, 4, 5):
            v = (fit if d < 5 else base).data_version
            for f in sorted((out / v / name).glob(f"s*_d{d}.json")):
                r = json.loads(f.read_text("utf-8"))
                if r["data_version"] != v or r["val_day"] != d:
                    raise SystemExit(f"{f}: 기록된 데이터 버전이나 검증일이 폴더와 다름")
                if conf is not None and r["config"] != conf:
                    raise SystemExit(f"{f}: 같은 조건인데 설정이 다름")
                conf = r["config"]
                p = f.with_suffix(".parquet")
                if not np.array_equal(pl.read_parquet(p)["tx_id"].to_numpy(), ids[d]):
                    raise SystemExit(f"{p}: 거래 순서가 입력과 다름")
                (dst / name).mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst / name), shutil.copy2(p, dst / name)
                n[name] = n.get(name, 0) + 1
    return dst, n


def full_seeds(folder):
    s = [tuple(map(int, f.stem[1:].split("_d"))) for f in folder.glob("s*_d*.json")]
    return sorted({a for a, _ in s if all((a, d) in s for d in (3, 4, 5))})


def enough_training(dst):
    """PLAN 1절에서 실행 전에 정한 '무증강이 충분히 학습됐는가': (a) 마지막 1,000회 동안 검증 AP 상승 0.05 이하, (b) 마지막 학습 AP 가 복제의 90% 이상."""
    def read(n):
        return [json.loads(f.read_text("utf-8")) for f in sorted((dst / n).glob("s*_d*.json"))]

    none, rep = read("aug_none"), read("aug_replicate")
    if not none or not rep:
        return None
    last = none[0]["history"][-1]["step"]
    rise = float(np.mean([r["history"][-1]["val_ap"] - next(h["val_ap"] for h in r["history"] if h["step"] >= last - 1000) for r in none]))

    def train(rs):
        return {(r["seed"], r["val_day"]): np.mean([h[-1]["train_ap"] for h in r["heads"]]) for r in rs if r.get("heads")}
    a, b = train(none), train(rep)
    k = sorted(set(a) & set(b))
    ratio = float(np.mean([a[i] for i in k]) / np.mean([b[i] for i in k])) if k else None
    return {"val_ap_rise_last_1000": rise, "train_ap_ratio_to_replicate": ratio, "cells_with_train_ap": len(k), "cells": len(none),
            "enough": None if ratio is None or len(none) < 15 else rise <= .05 and ratio >= .9}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fit-data", required=True, help="9/4 · 9/5 에 쓰는 입력(9/2~3 으로 적합)")
    p.add_argument("--base-data", required=True, help="9/6 에 쓰는 입력(9/2~5 로 적합)")
    p.add_argument("--pairs", default=str(ROOT / "configs/dl_lab_pairs.yaml"))
    p.add_argument("--boot", type=int, default=2000)
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    fit, base = load_bank070(a.fit_data), load_bank070(a.base_data)
    days = {k: tuple(json.loads((Path(d) / "manifest.json").read_text("utf-8"))["fit_scope"]["fit_days"]) for k, d in (("fit", a.fit_data), ("base", a.base_data))}
    if fit.data_version == base.data_version or days["fit"][1] >= 3 or days["base"][1] >= 5:
        raise SystemExit(f"적합한 날이 검증일보다 앞서지 않음: {days}, {fit.data_version}, {base.data_version}")
    pairs = {k: v for k, v in yaml.safe_load(Path(a.pairs).read_text("utf-8")).items() if k in FAMILIES}
    names = sorted({x for v in pairs.values() for pair in v for x in pair} | set(split14_lab.RUNS))
    dst, n = collect(a.out, names, fit, base)
    if not n:
        raise SystemExit("합칠 결과가 없음")
    merged, seeds = a.out / "merged_fit", {x: full_seeds(dst / x) for x in names}
    print(f"9/4 · 9/5 = {fit.data_version}(적합 {days['fit']}), 9/6 = {base.data_version}(적합 {days['base']})")
    print("모은 실행(15개면 다 모임):", {k: n.get(k, 0) for k in names}, "\n")
    res = {"versions": {"9/4-5": fit.data_version, "9/6": base.data_version}, "fit_days": days, "runs": n, "full_seeds": seeds, "enough_training": enough_training(dst)}

    print("== E14b (주입 과제, 실제 성능 아님)")
    split14_lab.main(["--out", str(merged)])

    def common(x, b):
        return len(set(seeds[x]) & set(seeds[b]))
    ready = {k: [q for q in v if common(*q) >= 2] for k, v in pairs.items()}
    ready = {k: v for k, v in ready.items() if v}
    if ready:
        tmp = merged / "pairs_used.yaml"
        tmp.write_text(yaml.safe_dump(ready, allow_unicode=True), "utf-8")
        compare_lab.main(["--out", str(merged), "--data", str(a.base_data), "--pairs", str(tmp), "--boot", str(a.boot)])
        f = merged / f"pairs_{base.bank}.csv"
        d = pl.read_csv(f)
        whole = {k: all(common(*q) == NEED for q in v) for k, v in pairs.items()}
        d = d.with_columns(pl.when(pl.col("seeds") < NEED).then(pl.lit("미완")).otherwise(pl.col("verdict")).alias("final"),
                           pl.col("family").replace_strict(whole, return_dtype=pl.Boolean).alias("holm_final"))
        d.write_csv(f)
        print("\n== 짝 비교 최종(미완 = 시드 5개가 다 없음)")
        for k in pairs:
            for x, b in pairs[k]:
                r = next((r for r in d.iter_rows(named=True) if (r["family"], r["x"], r["base"]) == (k, x, b)), None)
                print(f"  {k} {x} - {b}: " + (f"미완(함께 끝난 시드 {common(x, b)})" if r is None else
                      f"{r['diff']:+.4f} (시드 {r['seeds']}개 {r['seed_min']:+.4f}~{r['seed_max']:+.4f}, 95% {r['boot_lo']:+.4f}~{r['boot_hi']:+.4f}), "
                      f"보정 p {r['p_holm']:.3f}{'' if r['holm_final'] else '(묶음 미완, 중간값)'} → {r['final']}"))
    print("\n무증강 학습이 충분했나(PLAN 1절 기준):", res["enough_training"])
    (merged / "merge_fit.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
