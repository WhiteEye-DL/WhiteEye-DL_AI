"""이미 학습해 둔 로컬 GINE 가중치(12/12 E_gan, 시드 42 · 43)로 9/6~8 점수만 낸다(학습 없음, 라벨은 쓰지 않음).

Colab 5시드 실행(공식 기록 0.309)의 점수 파일은 Drive에 있어 로컬에 없다. 이 값은 같은 코드 · 설정의 로컬 재실행이다.
사용: python -B scripts/bank070/gine_local_scores.py --dl <ai-wk-dl 워크트리> --data <wk1212_012A> --cache <E_gan/cache> --out <폴더>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

ap = argparse.ArgumentParser()
for x in ("dl", "data", "cache", "out"):
    ap.add_argument(f"--{x}", type=Path, required=True)
a = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(a.dl / "src"))
torch.set_num_threads(6)
from whiteeye.dl070 import train as T  # noqa: E402
from whiteeye.dl070.data import load_bank070  # noqa: E402
from whiteeye.models.snapshot_train import predict_days  # noqa: E402

cfg = yaml.safe_load((a.dl / "configs/bank070_dl.yaml").read_text("utf-8"))
D = load_bank070(str(a.data))
assert (D.y[D.day > 5] == -1).all()          # 9/7~8 라벨은 불러오지 않음
for seed in (42, 43):
    G, _ = T.build_graph(D, D.y, "tx_hist_rel", cfg["gnn"], "cpu", None, seed)
    m, *_ = T.fit_gnn(G, {**cfg["gnn"], "epochs": 1}, seed, log=lambda s: None)      # 모델 모양만 얻으려고 1에폭 돌린 뒤 저장 가중치로 덮음
    m.load_state_dict(torch.load(a.cache / f"enc_012_s{seed}.pt", weights_only=True))
    m.eval()
    p = predict_days(m, G, range(1, 8))
    ref = np.load(a.cache / f"emb_012_s{seed}.npz")
    k = (D.day >= 1) & (D.day <= 5)
    assert (D.tx_id[k] == ref["tx"]).all()
    print(seed, "저장된 9/2~6 로짓과 최대 차이", float(np.abs(p[k] - ref["logit"]).max()), flush=True)
    o = D.day >= 5
    (a.out / f"GINE-local_s{seed}").mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"tx_id": D.tx_id[o], "score": p[o].astype(np.float64)}).write_parquet(a.out / f"GINE-local_s{seed}/scores.parquet")
