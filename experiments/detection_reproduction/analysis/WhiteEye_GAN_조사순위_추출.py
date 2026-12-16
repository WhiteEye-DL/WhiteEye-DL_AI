"""Save daily ranks of evaluation positives for the fixed graph and LightGBM models."""

import argparse
import csv
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import polars as pl
import torch
from whiteeye.evaluate import ap_auc, rank_order


def read_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "cache", "raw", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--heads", type=Path)
    parser.add_argument("--gine-ranks", type=Path, help="Reuse graph ranks instead of running graph inference.")
    parser.add_argument("--lightgbm-history", type=Path, help="Include the archived 55- and 47-input baselines.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--open-test", action="store_true", required=True,
                        help="이미 평가한 9/9~18 구간의 탐색 결과를 재현합니다.")
    args = parser.parse_args()
    if (args.heads is None) == (args.gine_ranks is None):
        parser.error("Provide either --heads or --gine-ranks.")
    return args


def rank_by_day(score, tx, day):
    order = rank_order(score, tx)
    order = order[np.argsort(day[order], kind="stable")]
    start = np.r_[0, np.flatnonzero(np.diff(day[order])) + 1]
    ordered_ranks = np.arange(1, len(order) + 1) - np.repeat(start, np.diff(np.r_[start, len(order)]))
    ranks = np.empty(len(order), dtype=np.int32)
    ranks[order] = ordered_ranks
    return ranks


def main():
    args = read_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.study.resolve() / "colab/score_paper.py"
    original_argv = sys.argv
    sys.argv = [str(source), "--study", str(args.study.resolve()), "--cache", str(args.cache),
                "--raw", str(args.raw), "--runs", str(args.archive), "--out", str(args.output),
                "--device", args.device, "--open-test"]
    try:
        team = runpy.run_path(str(source))
    finally:
        sys.argv = original_argv
    from experiments.bank_detection.storage import atomic, checksum
    from whiteeye_all_bank.augment import ConservativeHead
    from whiteeye_all_bank.run import GNN

    torch.set_num_threads(4)
    manifest = json.loads((args.cache / "manifest.json").read_text())
    if checksum(args.raw) != manifest["raw"]:
        raise ValueError("Raw CSV does not match the feature cache.")
    device = torch.device(args.device)
    cols = manifest["features"]
    named = {c["name"]: i for i, c in enumerate(cols)}
    config = SimpleNamespace(**json.loads((args.archive / "models/config_gnn.json").read_text()))
    nets = {}
    light = {}
    for seed in (42, 43, 44):
        if args.lightgbm_history is not None:
            for key, source in (("light55", args.archive / f"models/seed_{seed}/lightgbm/best.txt"),
                                ("light47", args.lightgbm_history / f"no_relation/seed_{seed}/best.txt")):
                booster = lgb.Booster(model_file=str(source))
                expected_size = {"light55": 55, "light47": 47}[key]
                if booster.num_feature() != expected_size:
                    raise ValueError(f"Feature count differs for {source}.")
                light[seed, key] = booster
        if args.heads is None:
            continue
        enc = args.archive / f"models/seed_{seed}/gine/best.pt"
        folder = args.heads / f"head{seed}"
        setup = json.loads((folder / "frontier_setup.json").read_text())
        if checksum(enc) != setup["encoder_sha256"] or setup["data_id"] != manifest["data_id"]:
            raise ValueError(f"Mismatched GINe checkpoint or cache for seed {seed}.")
        descriptor = SimpleNamespace(category_sizes=[len(v) + 1 for v in manifest["vocabulary"].values()])
        model = GNN(descriptor, "gine", config, seed, device)
        model.model.load_state_dict(torch.load(enc, map_location="cpu", weights_only=True))
        model.model.eval()
        heads = {}
        for arm in ("real", "replica", "interpolation", "gan"):
            head = ConservativeHead(model.model.classifier).to(device)
            head.load_state_dict(torch.load(folder / f"frontier_{arm}_best.pt", map_location="cpu", weights_only=True))
            heads[arm] = head.eval()
        nets[seed] = model, heads, setup["correction_max_logit"] / .8

    with args.reference.open(encoding="utf-8-sig", newline="") as stream:
        reference = {(r["bank"], int(r["seed"]), r["model"]): r for r in csv.DictReader(stream)
                     if r["period"] == "09-09_to_18"}
    names = ("view", "tx_id", "src", "dst", "day", "t", "y", "category", "features", "local_node")
    cached = {key: np.load(args.cache / f"{key}.npy", mmap_mode="r") for key in names}
    banks, codes = team["BANKS"], team["bank_codes"]()
    if any(codes[b] != c for b, c in manifest["target_codes"].items()):
        raise ValueError("Bank IDs differ from the fitted cache.")
    columns = ["tx_id", "t", "day", "is_laundering", "from_bank", "from_account", "to_bank", "to_account",
               *team["CATEGORIES"], *team["AMOUNTS"]]
    pool = (team["scan"](17).filter(pl.col("from_bank").is_in(banks) | pl.col("to_bank").is_in(banks))
            .select(columns).collect())
    formats = ["UNKNOWN", *manifest["vocabulary"]["payment_format"]]
    for bank in banks:
        file = args.output / f"bank_{bank}.parquet"
        day_file = args.output / "candidates" / f"bank_{bank}.parquet"
        if file.is_file() and day_file.is_file():
            continue
        view, _ = team["build"](bank, codes[bank], codes, pool, cached, manifest["target_codes"],
                                manifest, (args.output / "work" / bank).resolve())
        test = view.rows["test"]
        tx, day, y = (view.a[k][test] for k in ("tx_id", "day", "y"))
        positive = y == 1
        pos_rows = test[positive]
        table = {"bank": [bank] * len(pos_rows), "tx_id": tx[positive], "day": day[positive] + 1,
                 "t": view.a["t"][pos_rows],
                 "payment": [formats[i] for i in view.a["category"][pos_rows, -1]]}

        def prior(endpoint, direction):
            index = named[f"{endpoint}_{direction}_count_prior"]
            spec = cols[index]
            value = view.a["features"][pos_rows, index].astype(np.float64)
            if spec["transform"] != "identity":
                value = np.expm1(value * spec["std"] + spec["mean"])
            np.testing.assert_allclose(value, np.rint(value), atol=.01, rtol=2e-6)
            return np.rint(value).astype(np.int64)

        src_count, dst_count = (prior(end, "out") + prior(end, "in") for end in ("src", "dst"))
        local = view.a["local_node"]
        src_local, dst_local = (local[view.a[k][pos_rows]] for k in ("src", "dst"))
        assert np.all(src_local | dst_local)
        table["min_local_prior"] = np.minimum(np.where(src_local, src_count, np.iinfo(np.int64).max),
                                               np.where(dst_local, dst_count, np.iinfo(np.int64).max))

        if args.gine_ranks is not None:
            previous = pl.read_parquet(args.gine_ranks / file.name)
            for field in table:
                np.testing.assert_array_equal(previous[field].to_numpy(), table[field])
            table.update({field: previous[field].to_numpy() for field in previous.columns
                          if field.startswith("rank_")})

        for (seed, model), booster in light.items():
            inputs = view.tabular(test)
            score = booster.predict(inputs[:, :booster.num_feature()], raw_score=True, num_threads=4)
            key = {"light55": "lightgbm_full", "light47": "lightgbm_no_relation"}[model]
            expected = reference[bank, seed, key]
            ranks = rank_by_day(score, tx, day)[positive]
            np.testing.assert_allclose(ap_auc(y, score)["average_precision"], float(expected["AP"]), atol=1e-9, rtol=0)
            for k in (50, 100, 500):
                if (ranks <= k).sum() != int(expected[f"found_{k}"]):
                    raise ValueError(f"Stored evaluation differs for {bank} seed {seed} {model} at {k}.")
            table[f"rank_{model}_{seed}"] = ranks

        for seed, (net, heads, scale) in nets.items():
            net.data = view
            embedding = torch.as_tensor(net.predict(test, embedding=True), device=device)
            with torch.inference_mode():
                base = net.model.classifier(embedding).flatten().cpu().numpy()
                scores = {"gine": base,
                          **{arm: base + scale * head(embedding)[1].cpu().numpy() for arm, head in heads.items()}}
            for arm, score in scores.items():
                key = arm if arm == "gine" else f"frontier_{arm}"
                expected = reference[bank, seed, key]
                ranks = rank_by_day(score, tx, day)[positive]
                assert len(test) == int(expected["rows"]) and len(ranks) == int(expected["positives"])
                for k in (50, 100, 500):
                    if (ranks <= k).sum() != int(expected[f"found_{k}"]):
                        raise ValueError(f"Stored evaluation differs for {bank} seed {seed} {arm} at {k}.")
                table[f"rank_{arm}_{seed}"] = ranks
        days, counts = np.unique(day + 1, return_counts=True)
        atomic(day_file, lambda p: pl.DataFrame({"bank": [bank] * len(days), "day": days,
                                                 "candidates": counts}).write_parquet(p))
        atomic(file, lambda p: pl.DataFrame(table).write_parquet(p))
        print(f"{bank}: {len(test):,} candidates, {len(pos_rows)} positives, all review counts matched", flush=True)


if __name__ == "__main__":
    main()
