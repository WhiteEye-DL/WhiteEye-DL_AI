"""분할 프로필별 실패 분석 (Val 전용, Test 는 읽지 않음, 재학습 없음).

같은 프로필에서 돌린 실험들의 pred_val.parquet 을 읽어, 일별 상위 K 안에 든 양성 / 놓친 양성을
지급방식 · 패턴 · 그룹 여부 · 처음 보는 그룹 · 신규 계좌 · 이력 없음 으로 나눠 센다.
측정만 출력한다(해석은 문서에서 따로).

사용: python scripts/analyze_failures_profile.py --profile common_v1 \
        --runs D01_lgbm_basic D02_lgbm_hist D03_lgbm_relhist --seeds 42 43 44
결과: outputs/runs/<버전>/<프로필>/failures.md · failures.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from whiteeye.evaluate import UNGROUPED, selected_mask  # noqa: E402
from whiteeye.utils import env_dir, load_config, root_dir, save_json, work_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="common_v1")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--k", type=int, default=500)
    a = ap.parse_args()
    dcfg = load_config("data")
    man = json.loads((work_dir(dcfg) / "data_manifest.json").read_text("utf-8"))
    out = root_dir("outputs", dcfg) / "runs" / man["data_version"] / a.profile
    ev = pl.read_parquet(work_dir(dcfg) / "eval_val.parquet")
    fdir = env_dir("A", dcfg)
    ids = ev.select("tx_id")
    fs = ids.join(pl.read_parquet(fdir / "f_src.parquet", columns=["tx_id", "src_is_new", "src_out_cnt", "src_in_cnt"]),
                  on="tx_id", how="left", maintain_order="left")
    fd = ids.join(pl.read_parquet(fdir / "f_dst.parquet", columns=["tx_id", "dst_is_new", "dst_in_cnt", "dst_out_cnt"]),
                  on="tx_id", how="left", maintain_order="left")
    fp = ids.join(pl.read_parquet(fdir / "f_pair.parquet", columns=["tx_id", "pair_cnt"]), on="tx_id", how="left",
                  maintain_order="left")
    y = ev["is_laundering"].to_numpy().astype(bool)
    tie = ev["tx_id"].to_numpy()
    day = ev["day"].to_numpy()
    seg = {
        "지급방식": ev["payment_format"].to_numpy(),
        "패턴": ev["pattern_type"].fill_null(UNGROUPED).to_numpy(),
        "그룹": np.where(ev["group_id"].fill_null(UNGROUPED).to_numpy() == UNGROUPED, "그룹 없음", "그룹 있음"),
        "처음 보는 그룹": np.where(ev["first_seen_group"].fill_null(False).to_numpy(), "처음 봄", "Train 에도 있음"),
        "송금 계좌 신규": np.where(fs["src_is_new"].fill_null(1).to_numpy() > 0, "신규", "기존"),
        "받는 계좌 신규": np.where(fd["dst_is_new"].fill_null(1).to_numpy() > 0, "신규", "기존"),
        "송금 계좌 이력 없음": np.where((fs["src_out_cnt"].fill_null(0) + fs["src_in_cnt"].fill_null(0)).to_numpy() == 0,
                                 "이력 없음", "이력 있음"),
        "같은 거래쌍 이전 거래": np.where(fp["pair_cnt"].fill_null(0).to_numpy() > 0, "있음", "없음"),
    }
    res = {"profile": a.profile, "k_daily": a.k, "n_pos": int(y.sum()), "runs": {}, "segments": {}}
    hits = {}
    for r in a.runs:
        m = []
        for s in a.seeds:
            f = out / f"{r}_s{s}" / "pred_val.parquet"
            if not f.exists():
                continue
            p = ev.select("tx_id").join(pl.read_parquet(f), on="tx_id", how="left", maintain_order="left")
            sel = selected_mask(p["score"].to_numpy(), tie, day, a.k, "daily")
            m.append(sel & y)
        if m:
            hits[r] = np.mean(m, axis=0)      # 시드 평균 적중률(0~1)
            res["runs"][r] = {"n_seeds": len(m), "hits_mean": float(hits[r].sum())}
    for name, v in seg.items():
        rows = []
        for val in sorted(set(v[y].tolist())):
            mk = y & (v == val)
            row = {"값": str(val), "양성": int(mk.sum()), "전체 거래": int((v == val).sum())}
            for r, h in hits.items():
                row[r] = round(float(h[mk].sum() / max(mk.sum(), 1)), 3)
            rows.append(row)
        res["segments"][name] = rows
    allmiss = None
    if hits:
        allmiss = y & np.all([h == 0 for h in hits.values()], axis=0)
        res["n_missed_by_all"] = int(allmiss.sum())
    save_json(res, out / "failures.json")
    md = [f"# 실패 분석 — 프로필 {a.profile} (Val 9/7~8, 일별 상위 {a.k}, 시드 평균 재현율)", "",
          f"양성 {res['n_pos']}건. 측정만 적음(해석은 별도 문서).", ""]
    md += ["| 실험 | 시드 수 | 평균 적중 |", "|---|---|---|"]
    md += [f"| {r} | {v['n_seeds']} | {v['hits_mean']:.1f} |" for r, v in res["runs"].items()]
    if allmiss is not None:
        md += ["", f"모든 실험 · 시드에서 놓친 양성: {res['n_missed_by_all']}건"]
    for name, rows in res["segments"].items():
        md += ["", f"## {name}", "", "| 값 | 양성 | 전체 거래 | " + " | ".join(hits) + " |",
               "|---|---|---|" + "---|" * len(hits)]
        md += [f"| {r['값']} | {r['양성']} | {r['전체 거래']:,} | " + " | ".join(f"{r[k]:.3f}" for k in hits) + " |"
               for r in rows]
    (out / "failures.md").write_text("\n".join(md) + "\n", "utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
