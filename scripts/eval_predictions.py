"""다른 코드(예: MEGA-PNA-lite, GNN 노트북)로 만든 Val 예측을 공통 평가기로 채점한다.

입력 예측 파일(parquet 또는 csv) 규격
  tx_id : 공통 거래 ID = 원본 HI-Small_Trans.csv 의 데이터 행 순번(0부터, 헤더 제외)
  score : 원점수(클수록 위험). 확률로 바꾸거나 순위로 바꾸지 않은 값. 동점은 평가기가 tx_id 오름차순으로 정리
  Val(9/7~8) 거래 965,524건을 빠짐없이 한 번씩 넣는다. 빠지거나 중복되면 실패한다.

사용
  python scripts/eval_predictions.py preds.parquet --name D07_mega_pna_lite_s42 --profile common_v1 \
      --note "Colab T4, 12 epoch, 이웃 [10,5]"
결과: outputs/runs/<데이터 버전>/<프로필>/<이름>/ 에 metrics.json · report.md, summary.csv 에 한 줄 추가
(Test 예측은 받지 않는다. Val 만 채점)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from whiteeye.evaluate import EvalConfig, evaluate, to_markdown  # noqa: E402
from whiteeye.utils import load_config, root_dir, save_json, work_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("--name", required=True, help="실험 이름. D 번호로 시작 권장 (예: D07_mega_pna_lite_s42)")
    ap.add_argument("--profile", default="common_v1", help="학습에 쓴 분할 프로필 이름(기록용)")
    ap.add_argument("--note", default="", help="학습 설정 · GPU · 시간 등 메모")
    a = ap.parse_args()
    dcfg = load_config("data")
    ecfg = EvalConfig.from_yaml(load_config("eval"))
    man = json.loads((work_dir(dcfg) / "data_manifest.json").read_text("utf-8"))
    ev = pl.read_parquet(work_dir(dcfg) / "eval_val.parquet")
    fp = Path(a.pred)
    p = pl.read_parquet(fp) if fp.suffix == ".parquet" else pl.read_csv(fp)
    if not {"tx_id", "score"} <= set(p.columns):
        raise SystemExit("예측 파일에 tx_id, score 열이 필요")
    p = p.select(pl.col("tx_id").cast(pl.Int64), pl.col("score").cast(pl.Float64))
    if p["tx_id"].n_unique() != p.height:
        raise SystemExit("tx_id 중복")
    j = ev.select(pl.col("tx_id").cast(pl.Int64)).join(p, on="tx_id", how="left", maintain_order="left")
    miss = int(j["score"].is_null().sum())
    extra = p.height - (j.height - miss)
    if miss or extra:
        raise SystemExit(f"Val 거래와 맞지 않음: 빠짐 {miss}건, Val 밖 {extra}건 (Test 예측은 넣지 않습니다)")
    s = j["score"].to_numpy()
    if not np.isfinite(s).all():
        raise SystemExit("score 에 NaN/inf")
    meta = {"experiment": a.name, "source": "external", "pred_file": fp.name, "profile": a.profile, "note": a.note,
            "data_version": man["data_version"], "eval_split": "val", "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    rep = evaluate(ev, s, ecfg, meta=meta)
    out = root_dir("outputs", dcfg) / "runs" / man["data_version"] / a.profile
    od = out / a.name
    od.mkdir(parents=True, exist_ok=True)
    save_json(rep, od / "metrics.json")
    (od / "report.md").write_text(to_markdown(rep, f"{a.name} (Val, {man['data_version']}, 외부 예측)"), "utf-8")
    k = str(ecfg.k_default)
    row = {"experiment": a.name, "model": "external", "variant": a.note, "AP": rep["average_precision"],
           f"R@{k}_daily": rep["at_k"][k]["daily"]["recall"], "R@100_daily": rep["at_k"]["100"]["daily"]["recall"],
           "R@1000_daily": rep["at_k"]["1000"]["daily"]["recall"], "data_version": man["data_version"],
           "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    sf = out / "summary.csv"
    df = pl.DataFrame([row])
    if sf.exists():
        df = pl.concat([pl.read_csv(sf).filter(pl.col("experiment") != a.name), df], how="diagonal_relaxed")
    df.write_csv(sf)
    print(f"== {a.name}: AP {row['AP']:.4f} R@{k}d {row[f'R@{k}_daily']:.4f} → {od}")


if __name__ == "__main__":
    main()
