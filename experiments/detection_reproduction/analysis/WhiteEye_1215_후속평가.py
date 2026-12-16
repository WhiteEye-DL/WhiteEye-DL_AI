"""Score the feature-ablation or frozen-head checkpoints on the 24-bank paper split."""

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
from whiteeye.evaluate import ap_auc, at_k, selected_mask, threshold_metrics, best_f1_threshold


def save_rows(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def credit_changes(arms, view, bank, test_rows, pair, cases, select):
    """Count which labeled transactions enter or leave each day's review list."""
    day = view.a["day"][test_rows]
    y = view.a["y"][test_rows].astype(bool)
    ids = view.a["tx_id"][test_rows]
    payment = view.a["category"][test_rows, -1]
    for seed, model in arms:
        if not model.endswith("_gan"):
            continue
        score = arms[seed, model]
        objective = model.removesuffix("_gan")
        for reference in ("gine", f"{objective}_real", f"{objective}_replica", f"{objective}_interpolation"):
            if (seed, reference) not in arms:
                continue
            old = arms[seed, reference]
            for start, stop in ((8, 10), (10, 18), (8, 18)):
                window = (day >= start) & (day < stop)
                yy, tx, d, a, b = (column[window] for column in (y, ids, day, old, score))
                for k in (50, 100, 500):
                    prev, new = select(a, tx, d, k), select(b, tx, d, k)
                    added, lost = yy & new & ~prev, yy & prev & ~new
                    base = {"bank": bank, "seed": seed, "comparison": reference, "model": model,
                            "from_day": start + 1, "through_day": stop, "daily_k": k}
                    pair.append({**base, "added": int(added.sum()), "lost": int(lost.sum()),
                                 "both": int((yy & prev & new).sum()), "positives": int(yy.sum())})
                    p = payment[window]
                    for direction, mask in (("added", added), ("lost", lost)):
                        for i in np.flatnonzero(mask):
                            cases.append({**base, "direction": direction, "tx_id": int(tx[i]),
                                          "day": int(d[i]) + 1, "payment_category": int(p[i]),
                                          "reference_logit": float(a[i]), "gan_logit": float(b[i])})


def args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "cache", "raw", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ablation", type=Path)
    parser.add_argument("--heads", type=Path, help="Parent of head42, head43 and head44 folders")
    parser.add_argument("--head-objective", choices=("balanced", "frontier"), default="balanced")
    parser.add_argument("--light-match-trees", type=int, help="Also score the shared prefix of the full-input LightGBM")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--banks", nargs="+")
    parser.add_argument("--open-test", action="store_true", required=True,
                        help="이미 평가한 9/9~18 구간의 탐색 결과를 재현합니다.")
    return parser.parse_args()


def main():
    a = args()
    a.output.mkdir(parents=True, exist_ok=True)
    # Reuse the team's frozen feature transforms, bank IDs, and 24-bank candidate definition.
    original_argv = sys.argv
    source = a.study.resolve() / "colab/score_paper.py"
    sys.argv = [str(source), "--study", str(a.study.resolve()), "--cache", str(a.cache),
                "--raw", str(a.raw), "--runs", str(a.archive), "--out", str(a.output),
                "--device", "cpu", "--open-test"]
    if a.banks:
        sys.argv.extend(["--test-banks", *a.banks])
    try:
        team = runpy.run_path(str(source))
    finally:
        sys.argv = original_argv
    from experiments.bank_detection.storage import checksum
    from whiteeye_all_bank.augment import ConservativeHead
    from whiteeye_all_bank.run import GNN

    dev = a.cache / "manifest.json"
    manifest = json.loads(dev.read_text(encoding="utf-8"))
    if checksum(a.raw) != manifest["raw"]:
        raise ValueError("Raw CSV does not match the fitted cache.")
    heads = {}
    light = {}
    for seed in a.seeds:
        models = a.archive / f"models/seed_{seed}"
        full = lgb.Booster(model_file=str(models / "lightgbm/best.txt"))
        light[seed, "full"] = (full, 55)
        if a.light_match_trees is not None:
            prefix = lgb.Booster(model_str=full.model_to_string(num_iteration=a.light_match_trees))
            if prefix.current_iteration() != a.light_match_trees:
                raise ValueError(f"LightGBM seed {seed} has too few trees for the prefix comparison.")
            light[seed, f"full_{a.light_match_trees}_trees"] = (prefix, 55)
        if a.ablation:
            for name, size in (("transaction", 11), ("no_relation", 47), ("all_features", 55)):
                path = a.ablation / name / f"seed_{seed}/best.txt"
                if path.is_file():
                    light[seed, name] = (lgb.Booster(model_file=str(path)), size)
            recent_path = a.ablation / "recent_24h" / f"seed_{seed}/best.txt"
            if recent_path.is_file():
                config = json.loads((a.ablation / "inputs.json").read_text(encoding="utf-8"))
                indices = config["ablation"]["recent_24h"]["indices"]
                if len(indices) != 31:
                    raise ValueError("The recent-24-hour checkpoint must use 31 features.")
                light[seed, "recent_24h"] = (lgb.Booster(model_file=str(recent_path)), indices)
        if a.heads:
            best = models / "gine/best.pt"
            folder = a.heads / f"head{seed}"
            setup = json.loads((folder / f"{a.head_objective}_setup.json").read_text())
            if checksum(best) != setup["encoder_sha256"] or setup["data_id"] != manifest["data_id"]:
                raise ValueError(f"Head {seed} was trained on a different encoder or cache.")
            config = json.loads((a.archive / "models/config_gnn.json").read_text())
            network = GNN(SimpleNamespace(category_sizes=[
                len(v) + 1 for v in manifest["vocabulary"].values()]),
                "gine", SimpleNamespace(**config), seed, torch.device("cpu"))
            network.model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
            parts = {"gine": None}
            for name in setup.get("arms", ("real", "replica", "gan")):
                head = ConservativeHead(network.model.classifier)
                head.load_state_dict(torch.load(folder / f"{a.head_objective}_{name}_best.pt", weights_only=True))
                parts[f"{a.head_objective}_{name}"] = head.eval()
            network.correction_scale = setup["correction_max_logit"] / .8
            heads[seed] = network, parts

    names = ("view", "tx_id", "src", "dst", "day", "t", "y", "category", "features", "local_node")
    cached = {key: np.load(a.cache / f"{key}.npy", mmap_mode="r") for key in names}
    banks = team["BANKS"]
    codes = team["bank_codes"]()
    if any(codes[b] != c for b, c in manifest["target_codes"].items()):
        raise ValueError("The bank ID ordering differs from the fitted cache.")
    keep = ["tx_id", "t", "day", "is_laundering", "from_bank", "from_account", "to_bank", "to_account",
            *team["CATEGORIES"], *team["AMOUNTS"]]
    pool = (team["scan"](17).filter(pl.col("from_bank").is_in(banks) | pl.col("to_bank").is_in(banks))
            .select(keep).collect())
    answer, paired, changed_cases = [], [], []
    for bank in banks:
        view, _ = team["build"](bank, codes[bank], codes, pool, cached, manifest["target_codes"],
                                manifest, (a.output / "work" / bank).resolve())
        dev_rows, test_rows = view.rows["dev"], view.rows["test"]
        predictors = {
            (seed, "lightgbm_" + name): lambda rows, m=booster, cols=(
                slice(None, size) if isinstance(size, int) else size): m.predict(
                view.tabular(rows)[:, cols], raw_score=True, num_threads=2)
            for (seed, name), (booster, size) in light.items()
        }
        for seed, (net, parts) in heads.items():
            net.data = view
            embedding = {}
            for rows in (dev_rows, test_rows):
                if len(rows):
                    vec = net.predict(rows, embedding=True)
                    vectors = torch.as_tensor(vec)
                    with torch.inference_mode():
                        original = net.model.classifier(vectors).flatten().numpy()
                    embedding[id(rows)] = vectors, original

            @torch.inference_mode()
            def head_scores(rows, head, vectors, scale):
                v, original = vectors[id(rows)]
                return original if head is None else original + scale * head(v)[1].cpu().numpy()

            for name, head in parts.items():
                predictors[seed, name] = lambda rows, h=head, z=embedding, s=net.correction_scale: head_scores(rows, h, z, s)

        scores_by_model = {}
        for (seed, model), predict in predictors.items():
            y_dev = view.a["y"][dev_rows]
            if len(dev_rows) and y_dev.any():
                validation_score = predict(dev_rows)
                threshold = best_f1_threshold(y_dev, validation_score)
            else:
                threshold = None
            if bank in manifest["target_codes"] and model == "lightgbm_full":
                saved = pl.read_parquet(a.archive / f"models/seed_{seed}/lightgbm/{bank}/pred_dev.parquet")
                np.testing.assert_array_equal(saved["tx_id"].to_numpy(), view.a["tx_id"][dev_rows])
                np.testing.assert_allclose(saved["score"].to_numpy(), validation_score, atol=1e-5, rtol=0)
            if not len(test_rows):
                continue
            score = predict(test_rows)
            if model.startswith(a.head_objective + "_") or model == "gine":
                scores_by_model[seed, model] = score
            day = view.a["day"][test_rows]
            for period, mask in (("09-09_to_10", day < 10),
                                 ("09-11_to_18", day >= 10),
                                 ("09-09_to_18", np.ones(len(day), dtype=bool))):
                rows = test_rows[mask]
                y, s = view.a["y"][rows], score[mask]
                ids, days = view.a["tx_id"][rows], day[mask]
                found = [at_k(y, selected_mask(s, ids, days, k))["hits"] if len(rows) else 0 for k in (50, 100, 500)]
                answer.append({"bank": bank, "seed": seed, "model": model, "period": period,
                               "rows": len(rows), "positives": int(y.sum()),
                               "AP": ap_auc(y, s)["average_precision"],
                               "F1": threshold_metrics(y, s, threshold)["f1"] if len(rows) and threshold is not None else None,
                               "threshold": threshold, "found_50": found[0], "found_100": found[1],
                               "found_500": found[2]})
        save_rows(a.output / "bank_seed_results.csv", answer)
        if scores_by_model:
            credit_changes(scores_by_model, view, bank, test_rows, paired, changed_cases, selected_mask)
            save_rows(a.output / "paired_discovery.csv", paired)
            save_rows(a.output / "changed_positive_cases.csv", changed_cases)
        print(bank, len(test_rows), "scored", flush=True)


if __name__ == "__main__":
    main()
