"""Validate the team LightGBM and measure the contribution of shared feature blocks."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import polars as pl


class TrainingRows(lgb.Sequence):
    """Read the fixed training matrix in batches to avoid a second full copy in RAM."""

    batch_size = 32768

    def __init__(self, view):
        self.view = view

    def __len__(self):
        return len(self.view.train)

    def __getitem__(self, index):
        rows = self.view.train[index]
        if np.isscalar(rows):
            return self.view.tabular(np.asarray([rows]))[0].astype(np.float64)
        return self.view.tabular(rows)


def fit_fixed_trees(view, target, trees, seed, data_random_seed, threads):
    """Use the team's LightGBM parameters with a shared fixed tree budget."""
    params = {"objective": "binary", "learning_rate": .05, "num_leaves": 31, "min_data_in_leaf": 30,
              "lambda_l2": 10., "seed": seed, "num_threads": threads, "verbosity": -1,
              "data_random_seed": data_random_seed, "force_col_wise": True, "deterministic": True}
    path = target / f"fixed_{trees}.txt"
    if path.is_file():
        model = lgb.Booster(model_file=str(path))
        if model.current_iteration() != trees or model.num_feature() != view.count:
            raise ValueError(f"Saved model does not match the requested experiment: {path}")
        return model
    print(f"Preparing {len(view.train):,} rows × {view.count} features", flush=True)
    data = lgb.Dataset(TrainingRows(view), label=view.a["y"][view.train],
                       weight=view.a["weight"][view.train], categorical_feature=[0, 1, 2], params=params)

    def checkpoint(env):
        step = env.iteration + 1
        if step % 25 == 0:
            print(f"fixed {view.count} features, seed {seed}, {step}/{trees} trees", flush=True)
        if step % 50 == 0 or step == trees:
            temporary = target / "latest.tmp"
            env.model.save_model(str(temporary), num_iteration=step)
            temporary.replace(target / "latest.txt")

    staged = target / "latest.txt"
    resume = lgb.Booster(model_file=str(staged)) if staged.is_file() else None
    previous = resume.current_iteration() if resume is not None else 0
    if previous >= trees:
        model = resume
    else:
        model = lgb.train(params, data, num_boost_round=trees-previous, init_model=resume,
                          callbacks=[checkpoint], keep_training_booster=True)
    if model.current_iteration() != trees:
        raise ValueError("The model stopped before the fixed tree budget.")
    temporary = target / "best.tmp"
    model.save_model(str(temporary), num_iteration=trees)
    temporary.replace(path)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--arms", nargs="+", choices=("transaction", "no_relation", "recent_24h", "all_features"),
                        default=["transaction", "no_relation"])
    parser.add_argument("--max-trees", type=int, help="Optional cap for the ablation fit, in blocks of 20")
    parser.add_argument("--fixed-trees", type=int, help="Use the same tree count for every arm")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads in the fixed-tree fit")
    args = parser.parse_args()
    sys.path.insert(0, str(args.study.resolve()))
    from experiments.bank_detection.data import CATEGORIES
    from whiteeye_all_bank.data import BankViews
    from whiteeye_all_bank.run import metrics, train_lightgbm

    data = BankViews(args.cache)
    config = json.loads((args.archive / "models/config_lightgbm.json").read_text())
    if args.fixed_trees is not None and (
        args.fixed_trees <= 0 or args.threads <= 0 or args.max_trees is not None
    ):
        parser.error("--fixed-trees and --threads must be positive. Choose one tree-budget option.")
    if args.max_trees is not None:
        if args.max_trees <= 0 or args.max_trees % 20:
            parser.error("--max-trees must be a positive multiple of 20.")
        config["trees"] = args.max_trees
    args.output.mkdir(parents=True, exist_ok=True)
    all_columns = [*CATEGORIES, *(f["name"] for f in data.manifest["features"])]
    assert len(all_columns) == 55 and len(set(all_columns)) == 55
    blocks = {"transaction": list(range(11)), "no_relation": list(range(47)), "all_features": list(range(55)),
              "recent_24h": [*range(11), *[
                  i for i in range(11, 47) if
                  all_columns[i].endswith(("_count_60m", "_count_1440m")) or "_same_currency_24h_" in all_columns[i]
              ]]}
    if len(blocks["recent_24h"]) != 31:
        raise ValueError("Unexpected 24-hour feature list.")
    report = []

    class BlockView:
        def __init__(self, columns):
            self.a, self.targets, self.train = data.a, data.targets, data.train
            self.count = len(columns)
            self.features = np.asarray(columns[3:]) - len(CATEGORIES)

        def tabular(self, rows):
            categories = self.a["category"][rows].astype(np.float32)
            values = self.a["features"][rows[:, None], self.features[None, :]]
            return np.column_stack((categories, values))

    def record(seed, label, step, predict, verify_folder=None):
        for bank, splits in data.targets.items():
            rows = splits["dev"]
            score = predict(rows)
            if verify_folder:
                old = pl.read_parquet(verify_folder / bank / "pred_dev.parquet")
                np.testing.assert_array_equal(old["tx_id"].to_numpy(), data.a["tx_id"][rows])
                np.testing.assert_allclose(old["score"].to_numpy(), score, atol=1e-5, rtol=0)
            row = {k: v for k, v in metrics(data, rows, score, 500).items()
                   if k in ("AP", "F1", "positives", "rows", "found", "threshold")}
            report.append({"model": label, "seed": seed, "bank": bank, "trees": step, **row})
        with (args.output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=report[0].keys())
            writer.writeheader()
            writer.writerows(report)

    (args.output / "inputs.json").write_text(json.dumps({
        "shared_columns": all_columns,
        "ablation": {name: {"kept": [all_columns[i] for i in blocks[name]],
                            "removed": [c for i, c in enumerate(all_columns) if i not in blocks[name]],
                            "indices": blocks[name]} for name in args.arms},
        "split": {"train": "9/1–6", "dev": "9/7–8"},
        "fit": {"trees": args.fixed_trees or config["trees"],
                "selection": "fixed budget" if args.fixed_trees else
                "team mean AP, then tie-adjusted recall; 80-tree patience",
                "bin_sampling_seed": "Read from the associated archived full model when fitting a fixed budget.",
                "threads": args.threads if args.fixed_trees else 4},
        "cache_id": data.manifest["data_id"], "model_archive_data_id": config["data_id"],
        "lightgbm_version": lgb.__version__,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for seed in args.seeds:
        old = args.archive / f"models/seed_{seed}/lightgbm"
        full = lgb.Booster(model_file=str(old / "best.txt"))
        record(seed, "team_full", full.current_iteration(),
               lambda rows: full.predict(data.tabular(rows), raw_score=True, num_threads=4), old)
        print(f"seed {seed} original LightGBM scores reproduced", flush=True)
        if args.fixed_trees:
            if full.current_iteration() < args.fixed_trees:
                raise ValueError(f"Archived full model has fewer than {args.fixed_trees} trees.")
            recorded = re.search(r"^\[data_random_seed: (\d+)\]$",
                                 (old / "best.txt").read_text(encoding="utf-8"), re.MULTILINE)
            if recorded is None:
                raise ValueError(f"The original bin-sampling seed is missing from {old}.")
            data_random_seed = int(recorded.group(1))
            record(seed, "full_fixed", args.fixed_trees,
                   lambda rows: full.predict(data.tabular(rows), num_iteration=args.fixed_trees,
                                             raw_score=True, num_threads=4))
        for arm in args.arms:
            target = args.output / arm / f"seed_{seed}"
            target.mkdir(parents=True, exist_ok=True)
            view = BlockView(blocks[arm])
            if args.fixed_trees:
                step = args.fixed_trees
                model = fit_fixed_trees(view, target, step, seed, data_random_seed, args.threads)
                model.save_model(str(target / "best.txt"), num_iteration=step)
                predictor = lambda rows: model.predict(view.tabular(rows), raw_score=True, num_threads=4)
            else:
                predictor = train_lightgbm(view, target, SimpleNamespace(**config), seed)
                step = json.loads((target / "training.json").read_text())["best_tree"]
            record(seed, arm, step, predictor)
            print(f"seed {seed} {arm} complete, best={step}", flush=True)


if __name__ == "__main__":
    main()
