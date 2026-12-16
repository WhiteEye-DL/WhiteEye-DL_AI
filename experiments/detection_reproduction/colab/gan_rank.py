"""보정층의 실제 거래 손실을 순위 손실로 바꾼 확인 실험(한 가지만 미리 정해 한 번 실행). gan_controls.py와 같은 방식이고 원래 실행 폴더에는 쓰지 않는다.

원래 손실은 확률 크기를 맞추는 BCE라서, 양성 가중 35.8로 학습해 점수가 높아진 GINe를 전체적으로 내리려 한다.
여기서는 점수 크기 대신 "실제 양성이 정상보다 위에 있는가"만 본다: 평균 softplus(정상 점수 - 양성 점수 + 0.15).
  rank_gan       : 생성 사례를 쓴 보정층
  rank_head_only : 생성 사례만 뺀 같은 보정층
사용: python gan_rank.py --study code --cache work/data/ID --run runs/ID --out controls_rank --seeds 42 43
"""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

p = argparse.ArgumentParser()
for n in ("study", "cache", "run", "out"):
    p.add_argument("--" + n, type=Path, required=True)
p.add_argument("--seeds", type=int, nargs="+", required=True)
a = p.parse_args()
sys.dont_write_bytecode = True
sys.path.insert(0, str(a.study.resolve()))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from experiments.bank_detection.storage import read_json  # noqa: E402
from whiteeye_all_bank import augment as A, data as D, run as R  # noqa: E402
from whiteeye_all_bank.epoch_report import train_ap_probe, write_epoch_report  # noqa: E402


class Rank:
    def __init__(self, use_fake):
        self.use_fake = use_fake

    def binary_cross_entropy_with_logits(self, score, target):
        return F.softplus(score[target == 0][None, :] - score[target == 1][:, None] + .15).mean()

    def softplus(self, x):
        return F.softplus(x) if self.use_fake else x * 0

    def __getattr__(self, name):
        return getattr(F, name)


config, data = read_json(a.run / "config.json"), D.BankViews(a.cache)
args = SimpleNamespace(**config)
probe, meta = train_ap_probe(data, args.train_ap_size)
for seed in a.seeds:
    gine, gan = a.run / f"seed_{seed}/gine", a.run / f"seed_{seed}/gine_gan"
    net = R.GNN(data, "gine", args, seed, torch.device("cpu"))
    net.model.load_state_dict(torch.load(gine / "best.pt", map_location="cpu", weights_only=True))
    with np.load(gan / "generated.npz") as z:
        made = z["vectors"], z["payment"]
    store, cached, generate = next((gan / "embeddings").iterdir()), A.cached_embeddings, A.generate
    A.cached_embeddings = lambda n, d, rows, place: cached(n, d, rows, store)
    A.generate = lambda *x, **k: made
    for arm, use in (("rank_gan", True), ("rank_head_only", False)):
        A.F, folder = Rank(use), a.out / f"seed_{seed}" / arm
        predict = A.train_gan_head(net, data, folder, gine, args, seed, torch.device("cpu"), probe)
        A.F = F
        write_epoch_report(folder, seed, "gine_gan", meta)
        R.atomic(folder / "results.csv", R.pl.DataFrame(R.record(data, predict, folder, args.k, seed, arm)).write_csv)
        h = read_json(folder / "training.json")
        print(seed, arm, "최고", h["best_epoch"], [round(x["validation"][0], 5) for x in h["history"]],
              {b: round(read_json(folder / b / "metrics_dev.json")["AP"], 4) for b in data.targets}, flush=True)
    A.cached_embeddings, A.generate = cached, generate
