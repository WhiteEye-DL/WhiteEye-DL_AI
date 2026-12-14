"""개별(A) GINe — 전종문 님 통합(P) GINe 와 같은 코드 · 특성 · 구조로, 한 은행의 학습 거래만 쓴다(준비용. 작성자 확인 뒤 실행).

  python scripts/bank070/run_single_gine.py --study <풀어 둔 study 폴더> --cache <통합 실행이 만든 cache 폴더> --inputs <입력 폴더> \
      --out <결과 폴더> --bank 012 --seeds 42 43 44 [--updates-per-epoch 6318]
- 작성자 코드는 복사하거나 고치지 않고 --study 경로에서 불러온다. 바꾸는 것은 학습 행(그 은행의 관측본)과 그에 따른 양성 가중치, 선택 은행뿐이다.
- 특성과 표준화는 통합 실행의 캐시 그대로다(표준화 평균은 전체 은행 학습일 기준). 그래프는 원래 은행별로 떨어져 있어 바뀌지 않는다.
- --updates-per-epoch 0(기본) = 그 은행 거래를 한 바퀴. N = 한 에폭에 N 번 갱신(모자라면 다시 섞어 되풀이) → 통합과 갱신 수를 맞춘 비교.
- 9/6 만 채점한다. 9/7~8 라벨은 쓰지 않는다.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl


def single_bank(data, bank):
    """통합 자료에서 한 은행의 관측본만 학습 · 검증 대상으로 남긴 얕은 복사본. 배열은 공유한다."""
    d = copy.copy(data)
    code = data.manifest["target_codes"][bank]
    d.train_by_day = {k: r[data.a["view"][r] == code] for k, r in data.train_by_day.items()}
    d.train = np.concatenate(list(d.train_by_day.values()))
    d.targets = {bank: {"dev": data.targets[bank]["dev"]}}
    y = data.a["y"][d.train]
    d.manifest = {**data.manifest, "audit": {**data.manifest["audit"], "train_unique": len(y), "train_positive_unique": int(y.sum())}}
    return d


def cycle(batches, epoch, n):
    """한 바퀴(batches)를 되풀이해 정확히 n 번. 되풀이마다 다른 순서로 섞는다. n=0 이면 한 바퀴."""
    if not n:
        yield from batches(epoch)
        return
    k = r = 0
    while k < n:
        for b in batches(epoch * 100_000 + r):
            yield b
            k += 1
            if k >= n:
                return
        r += 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True, help="HI-Small_Trans.csv · eval_train.parquet · eval_val.parquet 폴더")
    p.add_argument("--raw", type=Path, help="원본 CSV 가 다른 곳에 있을 때")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--local", type=Path, default=Path("/content/whiteeye_all_bank/work/data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bank", required=True, choices=("001", "012", "070"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--updates-per-epoch", type=int, default=0)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--fanout", type=int, nargs=2, default=[12, 6])
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--k", type=int, default=500)
    p.add_argument("--device", default="cuda")
    p.add_argument("--build-cache", action="store_true", help="캐시가 없을 때 만드는 것을 허용(전체 은행, RAM 많이 씀)")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(a.study.resolve()))
    import torch
    from whiteeye_all_bank.data import prepare
    from whiteeye_all_bank.run import GNN, metrics
    if not a.build_cache and not list(a.cache.glob("*/manifest.json")):
        raise SystemExit(f"{a.cache}: 통합 실행의 캐시가 없음. 통합 실행이 끝난 뒤 돌리거나 --build-cache")
    data = single_bank(prepare(a.raw or a.inputs / "HI-Small_Trans.csv", a.inputs / "eval_train.parquet", a.inputs / "eval_val.parquet", a.cache, a.local), a.bank)
    one_round = sum(-(-len(r) // a.batch) for r in data.train_by_day.values())
    conf = {"bank": a.bank, "batch": a.batch, "fanout": a.fanout, "epochs": a.epochs, "updates_per_epoch": a.updates_per_epoch or one_round,
            "one_round": one_round, "data_id": data.manifest["data_id"], "n_train": len(data.train), "n_pos_train": int(data.a["y"][data.train].sum())}
    print(json.dumps(conf, ensure_ascii=False), flush=True)
    for s in a.seeds:
        folder = a.out / f"single_gine_{a.bank}_u{a.updates_per_epoch}" / f"s{s}"
        done = folder / "result_0906.json"
        if done.exists():
            if json.loads(done.read_text("utf-8"))["config"] != conf:
                raise SystemExit(f"{done}: 다른 설정의 결과가 이미 있음")
            continue
        t = time.time()
        net = GNN(data, "gine", a, s, torch.device(a.device))
        one = net.batches
        net.batches = lambda epoch, one=one: cycle(one, epoch, a.updates_per_epoch)
        folder.mkdir(parents=True, exist_ok=True)
        net.fit(folder)
        rows = data.targets[a.bank]["dev"]
        sc = net.predict(rows)
        pl.DataFrame({"tx_id": data.a["tx_id"][rows], "score": sc}).write_parquet(folder / "pred_0906.parquet")
        m = metrics(data, rows, sc, a.k)
        log = json.loads((folder / "training.json").read_text("utf-8"))
        r = {"config": conf, "seed": s, "AP": m["AP"], "found_500": m["found"], "positives": m["positives"], "best_epoch": log["best_epoch"],
             "updates_run": len(log["history"]) * conf["updates_per_epoch"], "updates_at_best": log["best_epoch"] * conf["updates_per_epoch"],
             "n_params": sum(q.numel() for q in net.model.parameters()), "minutes": round((time.time() - t) / 60, 1)}
        done.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
        print(f"{a.bank} s{s}: 9/6 AP {r['AP']:.4f} 상위 {a.k}에 {r['found_500']}/{r['positives']}, 선택 에폭 {r['best_epoch']}, 갱신 {r['updates_run']}, {r['minutes']}분", flush=True)
    print("SINGLE_GINE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
