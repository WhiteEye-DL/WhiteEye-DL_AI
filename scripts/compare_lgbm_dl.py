"""common_v1 시드별 비교표 + LightGBM · 정형 딥러닝 4분할 분석 (Val 전용, Test 는 읽지 않음, 재학습 없음).

1) 시드 비교: 실험별 시드 42/43/44 의 AP · 일별 Recall@100/300/500/1000 · 발견 양성 수(일별 상위 500)
   · 그룹 발견률 · 그룹 없는 양성 재현율 · 학습 시간 · 메모리 → 평균 · 표준편차(표본, ddof=1)
2) 4분할: 기준 LightGBM(--lgbm) 과 딥러닝(--dl) 의 "탐지" = 일별 상위 K 에 든 시드가 과반.
   양성 거래를 LightGBM만 / 딥러닝만 / 둘 다 / 둘 다 놓침 으로 나눠 지급 방식 · 금액 · 통화 · 계좌 거래량 ·
   신규 계좌 · 이력 · 거래쌍 이력 · 대형(허브) 계좌 연결 · 패턴 그룹 별로 센다. 측정만 출력(인과 단정 안 함).

허브 계좌: 학습 구간(common_v1 day 1~4) 거래 수(송금+수취) ≥ --hub-min 인 계좌. 라벨은 쓰지 않는다.
사용: python scripts/compare_lgbm_dl.py --lgbm D03_lgbm_relhist --dl D06_resmlp_relhist D05_mlp_relhist
결과: outputs/runs/<버전>/common_v1/compare_lgbm_dl.{md,json}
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
from whiteeye.utils import env_dir, load_config, processed_dir, root_dir, save_json, work_dir  # noqa: E402

D_RUNS = ["D01_lgbm_basic", "D02_lgbm_hist", "D03_lgbm_relhist", "D04_mlp_basic", "D05_mlp_relhist", "D06_resmlp_relhist"]
KS = (100, 300, 500, 1000)


def seed_table(out: Path, runs: list[str], seeds: list[int]) -> list[dict]:
    rows = []
    for r in runs:
        vals = []
        for s in seeds:
            f = out / f"{r}_s{s}" / "metrics.json"
            if not f.exists():
                continue
            m = json.loads(f.read_text("utf-8"))
            v = {"seed": s, "AP": m["average_precision"]}
            for k in KS:
                v[f"R@{k}"] = m["at_k"][str(k)]["daily"]["recall"]
            v["hits@500"] = m["at_k"]["500"]["daily"]["hits"]
            v["group_disc"] = m["groups"]["group_discovery_rate"]
            v["ungrouped_R"] = m["groups"]["ungrouped_positives"]["recall"]
            v["train_sec"] = m["timing"]["train_sec"]
            v["rss_mb"] = m["timing"].get("rss_mb")
            vals.append(v)
        if not vals:
            continue
        agg = {"run": r, "n_seeds": len(vals), "seeds": [v["seed"] for v in vals], "per_seed": vals}
        for key in vals[0]:
            if key == "seed":
                continue
            arr = np.array([v[key] for v in vals if v[key] is not None], dtype=float)
            agg[key] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else None,
                        "min": float(arr.min()), "max": float(arr.max())}
        rows.append(agg)
    return rows


def majority_selected(out, run, seeds, ev, tie, day, k):
    sels = []
    for s in seeds:
        f = out / f"{run}_s{s}" / "pred_val.parquet"
        if f.exists():
            p = ev.select("tx_id").join(pl.read_parquet(f), on="tx_id", how="left", maintain_order="left")
            sels.append(selected_mask(p["score"].to_numpy(), tie, day, k, "daily"))
    if not sels:
        raise SystemExit(f"예측 없음: {run}")
    return np.sum(sels, axis=0) * 2 > len(sels), len(sels)


def bins(x, edges, labels):
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), labels[-1], dtype=object)
    for i in range(len(edges) - 1, -1, -1):
        out[x < edges[i]] = labels[i]
    out[np.isnan(x)] = "결측"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="common_v1")
    ap.add_argument("--lgbm", default="D03_lgbm_relhist")
    ap.add_argument("--dl", nargs="+", default=["D06_resmlp_relhist", "D05_mlp_relhist"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--k", type=int, default=500)
    ap.add_argument("--hub-min", type=int, default=1000)
    a = ap.parse_args()
    dcfg = load_config("data")
    man = json.loads((work_dir(dcfg) / "data_manifest.json").read_text("utf-8"))
    out = root_dir("outputs", dcfg) / "runs" / man["data_version"] / a.profile
    res: dict = {"profile": a.profile, "k_daily": a.k, "data_version": man["data_version"]}

    # 1) 시드 비교
    res["seed_table"] = seed_table(out, D_RUNS, a.seeds)

    # 2) 4분할
    ev = pl.read_parquet(work_dir(dcfg) / "eval_val.parquet")
    base = pl.read_parquet(processed_dir(dcfg) / "base.parquet",
                           columns=["tx_id", "src", "dst", "day", "amount_paid_usd", "payment_currency"])
    tr = base.filter(pl.col("day").is_between(1, 4))
    deg = pl.concat([tr.select(pl.col("src").alias("acct")), tr.select(pl.col("dst").alias("acct"))]).group_by("acct").len()
    hubs = set(deg.filter(pl.col("len") >= a.hub_min)["acct"].to_list())
    vb = ev.select("tx_id").join(base.select(["tx_id", "amount_paid_usd", "payment_currency"]), on="tx_id", how="left",
                                 maintain_order="left")
    fdir = env_dir("A", dcfg)
    ids = ev.select("tx_id")
    fs = ids.join(pl.read_parquet(fdir / "f_src.parquet", columns=["tx_id", "src_is_new", "src_out_cnt", "src_in_cnt"]),
                  on="tx_id", how="left", maintain_order="left")
    fd = ids.join(pl.read_parquet(fdir / "f_dst.parquet", columns=["tx_id", "dst_is_new", "dst_in_cnt", "dst_out_cnt"]),
                  on="tx_id", how="left", maintain_order="left")
    fp = ids.join(pl.read_parquet(fdir / "f_pair.parquet", columns=["tx_id", "pair_cnt"]), on="tx_id", how="left",
                  maintain_order="left")
    y = ev["is_laundering"].to_numpy().astype(bool)
    tie, day = ev["tx_id"].to_numpy(), ev["day"].to_numpy()
    src, dst = ev["src"].to_numpy(), ev["dst"].to_numpy()
    hub_src = np.isin(src, list(hubs))
    hub_dst = np.isin(dst, list(hubs))
    src_hist = (fs["src_out_cnt"].fill_null(0) + fs["src_in_cnt"].fill_null(0)).to_numpy()
    pf = ev["payment_format"].to_numpy()
    seg = {
        "지급 방식": pf,
        "ACH 여부": np.where(pf == "ACH", "ACH", "비ACH"),
        "금액(USD)": bins(vb["amount_paid_usd"].to_numpy(), [1e3, 1e4, 1e5, 1e6],
                        ["<1천", "1천~1만", "1만~10만", "10만~100만", "≥100만"]),
        "통화 다름": np.where(ev["cross_currency"].to_numpy().astype(int) == 1, "다름", "같음"),
        "송금 통화": vb["payment_currency"].to_numpy(),
        "송금 계좌 과거 거래 수": bins(src_hist, [1, 10, 100, 1000], ["0", "1~9", "10~99", "100~999", "≥1000"]),
        "송금 계좌 신규": np.where(fs["src_is_new"].fill_null(1).to_numpy() > 0, "신규", "기존"),
        "받는 계좌 신규": np.where(fd["dst_is_new"].fill_null(1).to_numpy() > 0, "신규", "기존"),
        "같은 거래쌍 이전 거래": np.where(fp["pair_cnt"].fill_null(0).to_numpy() > 0, "있음", "없음"),
        "허브 계좌 연결": np.select([hub_src & hub_dst, hub_src, hub_dst], ["양쪽 허브", "송금 쪽 허브", "받는 쪽 허브"], "허브 아님"),
        "패턴 그룹": np.where(ev["group_id"].fill_null(UNGROUPED).to_numpy() == UNGROUPED, "그룹 없음", "그룹 있음"),
        "패턴 유형": ev["pattern_type"].fill_null(UNGROUPED).to_numpy(),
    }
    non_ach_pos = y & (pf != "ACH")
    hub_linked = hub_src | hub_dst
    res["hub"] = {"hub_min": a.hub_min, "n_hubs": len(hubs), "non_ach_pos": int(non_ach_pos.sum()),
                  "non_ach_pos_hub_linked": int((non_ach_pos & hub_linked).sum()),
                  "ach_pos_hub_linked": int((y & (pf == "ACH") & hub_linked).sum()),
                  "val_tx_hub_linked": int(hub_linked.sum()), "val_pos_hub_linked": int((y & hub_linked).sum())}

    lsel, nl = majority_selected(out, a.lgbm, a.seeds, ev, tie, day, a.k)
    res["quad"] = {}
    for dl in a.dl:
        dsel, nd = majority_selected(out, dl, a.seeds, ev, tie, day, a.k)
        q = np.select([lsel & dsel, lsel & ~dsel, ~lsel & dsel], ["둘 다", "LightGBM만", "딥러닝만"], "둘 다 놓침")
        groups = ["둘 다", "LightGBM만", "딥러닝만", "둘 다 놓침"]
        r = {"lgbm_seeds": nl, "dl_seeds": nd, "counts": {g: int((y & (q == g)).sum()) for g in groups},
             "neg_selected": {"LightGBM": int((~y & lsel).sum()), dl: int((~y & dsel).sum()),
                              "둘 다": int((~y & lsel & dsel).sum())}, "segments": {}}
        for name, v in seg.items():
            rows = []
            for val in sorted(set(v[y].tolist()), key=str):
                mk = y & (v == val)
                row = {"값": str(val), "양성": int(mk.sum())}
                row.update({g: int((mk & (q == g)).sum()) for g in groups})
                rows.append(row)
            r["segments"][name] = rows
        res["quad"][dl] = r
    save_json(res, out / "compare_lgbm_dl.json")

    md = [f"# 정형 모델 시드 비교 · LightGBM vs 정형 딥러닝 4분할 ({a.profile}, Val 9/7~8)", "",
          "측정값만 적음. 특정 변수와 라벨의 관계만으로 원인을 단정하지 않는다.", "",
          "## 1. 시드별 결과 (평균 ± 표준편차, 시드 42/43/44)", "",
          "| 실험 | 시드 | AP | R@100 | R@300 | R@500 | R@1000 | 발견 양성(상위500) | 그룹 발견률 | 그룹 없는 양성 R | 학습 초 | 메모리 MB |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def f(d, p=3):
        if d is None:
            return "-"
        s = f"{d['mean']:.{p}f}"
        return s + (f" ± {d['std']:.{p}f}" if d.get("std") is not None else "")

    for r in res["seed_table"]:
        md.append(f"| {r['run']} | {r['n_seeds']} | {f(r['AP'])} | {f(r['R@100'])} | {f(r['R@300'])} | {f(r['R@500'])} | "
                  f"{f(r['R@1000'])} | {f(r['hits@500'], 1)} | {f(r['group_disc'])} | {f(r['ungrouped_R'])} | "
                  f"{f(r['train_sec'], 0)} | {f(r.get('rss_mb'), 0)} |")
    h = res["hub"]
    md += ["", f"## 2. 허브 계좌 (학습 구간 거래 수 ≥ {h['hub_min']})", "",
           f"- 허브 계좌 {h['n_hubs']}개 · 허브와 연결된 Val 거래 {h['val_tx_hub_linked']:,}건 중 양성 {h['val_pos_hub_linked']}건",
           f"- 비ACH 양성 {h['non_ach_pos']}건 중 허브 연결 {h['non_ach_pos_hub_linked']}건 · ACH 양성 중 허브 연결 {h['ach_pos_hub_linked']}건"]
    for dl, r in res["quad"].items():
        md += ["", f"## 3. 4분할 — {a.lgbm} vs {dl} (시드 과반 기준, 일별 상위 {a.k})", "",
               "양성: " + " · ".join(f"{g} {c}" for g, c in r["counts"].items()),
               f"상위 {a.k}에 든 음성(오탐): " + " · ".join(f"{g} {c:,}" for g, c in r["neg_selected"].items())]
        for name, rows in r["segments"].items():
            md += ["", f"### {name}", "", "| 값 | 양성 | 둘 다 | LightGBM만 | 딥러닝만 | 둘 다 놓침 |", "|---|---|---|---|---|---|"]
            md += [f"| {x['값']} | {x['양성']} | {x['둘 다']} | {x['LightGBM만']} | {x['딥러닝만']} | {x['둘 다 놓침']} |"
                   for x in rows]
    (out / "compare_lgbm_dl.md").write_text("\n".join(md) + "\n", "utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
