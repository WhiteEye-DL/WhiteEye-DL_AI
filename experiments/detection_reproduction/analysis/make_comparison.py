"""Build the 24-bank AP report and its five-bank presentation excerpt."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


MODELS = {
    "GAT": "gat",
    "GINe": "gine",
    "LightGBM": "lightgbm_no_relation",
    "GINe+GAN": "frontier_gan",
}
SEEDS = {42, 43, 44}
PERIODS = {"9/9~18", "09-09_to_18"}
METRICS = ("AP", "F1", "found_50", "found_100", "found_500")


def read_scores(path, accepted):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream)
                if row["period"] in PERIODS and row["model"] in accepted]


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-reference", type=Path, required=True)
    parser.add_argument("--rescored-graphs", type=Path, help="Optional matching GINe and GINe+GAN re-evaluation")
    parser.add_argument("--lightgbm", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    graph_models = {"gat", "gine", "frontier_gan"}
    scores = read_scores(args.graph_reference, graph_models if args.rescored_graphs is None else {"gat"})
    if args.rescored_graphs is not None:
        scores.extend(read_scores(args.rescored_graphs, graph_models - {"gat"}))
    scores.extend(read_scores(args.lightgbm, {"lightgbm_no_relation"}))

    banks = defaultdict(dict)
    for row in scores:
        key = row["model"], int(row["seed"])
        if key in banks[row["bank"]]:
            raise ValueError(f"Duplicate evaluation: {row['bank']} {key}")
        banks[row["bank"]][key] = row
    if len(banks) != 24:
        raise ValueError("The comparison must include all 24 banks.")

    required = {(model, seed) for model in MODELS.values() for seed in SEEDS}
    results = []
    for bank, entries in sorted(banks.items()):
        sizes = {(int(row["rows"]), int(row["positives"])) for row in entries.values()}
        if set(entries) != required or len(sizes) != 1:
            raise ValueError(f"Models or evaluation counts do not match for bank {bank}.")
        _, positives = sizes.pop()
        summary = {"Bank": bank, "Positives": positives}
        for label, model in MODELS.items():
            for metric in METRICS:
                values = [entries[model, seed][metric] for seed in sorted(SEEDS)]
                summary[f"{label} {metric}"] = mean(map(float, values)) if all(values) else None
        summary["GAN minus GINe AP"] = summary["GINe+GAN AP"] - summary["GINe AP"]
        summary["GAN minus LightGBM AP"] = summary["GINe+GAN AP"] - summary["LightGBM AP"]
        summary["Passes AP screen"] = min(summary["GAN minus GINe AP"],
                                          summary["GAN minus LightGBM AP"]) > 1e-9
        results.append(summary)

    ranked = sorted(results, key=lambda row: (not row["Passes AP screen"],
                                             -row["GAN minus GINe AP"], row["Bank"]))
    featured = [row for row in ranked if row["Passes AP screen"]][:5]
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "comparison_24_banks.csv", ranked)
    columns = ["Bank", *[f"{m} AP" for m in MODELS]]
    table = [{column: row[column] for column in columns} for row in featured]
    table.append({"Bank": "5-bank average",
                  **{column: mean(row[column] for row in featured) for column in columns[1:]}})
    write(args.output / "presentation_5_banks.csv", table)


if __name__ == "__main__":
    main()
