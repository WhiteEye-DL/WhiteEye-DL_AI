"""Compare matched bank/day positive ranks under fixed review budgets."""

import argparse
import csv
from pathlib import Path

import numpy as np
import polars as pl


SEEDS = (42, 43, 44)
MODELS = ("gine", "gan", "light55", "light47", "replica", "interpolation", "real")
CAPS = (10, 20, 50, 100, 500)
SHOWCASE = ("001", "001267", "0213", "011", "012")


def write(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def ranks(frame, model, seed):
    return frame[f"rank_{model}_{seed}"].to_numpy()


def view_metrics(frame, candidate_days, k, seed, meta):
    """Keep the bank/transaction/seed as the unit for the paired analysis."""
    seeds = SEEDS if seed == "all" else (seed,)
    positives = {m: np.concatenate([ranks(frame, m, s) for s in seeds]) <= k for m in MODELS}
    reviews = int(np.minimum(candidate_days["candidates"].to_numpy(), k).sum()) * len(seeds)
    per_bank = frame["bank"].to_numpy().tolist() * len(seeds)
    for model, detected in positives.items():
        counts = {bank: [0, 0] for bank in sorted(set(per_bank))}
        for bank, hit in zip(per_bank, detected):
            counts[bank][0] += int(hit)
            counts[bank][1] += 1
        yield {**meta, "K": k, "seed": seed, "model": model, "positives": len(detected),
               "found": int(detected.sum()), "not_found": int((~detected).sum()),
               "pooled_recall": float(detected.mean()),
               "bank_mean_recall": float(np.mean([n/d for n, d in counts.values()])),
               "reviewed": reviews, "found_per_100_reviews": (100 * int(detected.sum()) / reviews if reviews else None)}


def compare(frame, cap, seed, meta):
    seeds = SEEDS if seed == "all" else (seed,)
    hit = {m: np.concatenate([ranks(frame, m, s) <= cap for s in seeds]) for m in MODELS}
    gan = hit["gan"]
    real_control, duplication, interpolation = (hit[m] for m in ("real", "replica", "interpolation"))
    for comparator in ("gine", "light55", "light47", "replica"):
        old = hit[comparator]
        yield {**meta, "K": cap, "seed": seed, "reference": comparator,
               "positives": len(old), "reference_found": int(old.sum()), "gan_found": int(gan.sum()),
               "gan_only": int((gan & ~old).sum()), "reference_only": int((old & ~gan).sum()),
               "both": int((gan & old).sum()), "neither": int((~gan & ~old).sum()),
               "gan_only_over_gine_and_this": int((gan & ~old & ~hit["gine"]).sum()),
               "gan_only_over_all_gine_controls": int(
                   (gan & ~hit["gine"] & ~real_control & ~duplication & ~interpolation).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.ranks.glob("bank_*.parquet"))
    if len(files) != 24:
        raise ValueError("All 24 evaluated banks are required.")
    args.output.mkdir(parents=True, exist_ok=True)
    frame = pl.concat([pl.read_parquet(f) for f in files])
    candidates = pl.concat([pl.read_parquet(args.ranks / "candidates" / f.name) for f in files])
    assert frame.select("bank", "tx_id").unique().height == frame.height
    assert candidates.select("bank", "day").unique().height == candidates.height

    windows = {"09-09_to_18": (9, 18), "09-09_to_10": (9, 10), "09-11_to_18": (11, 18)}
    scopes = {"24_banks": sorted(frame["bank"].unique()), "5_showcase_banks": SHOWCASE}
    scores, pairs, budgets, by_bank = [], [], [], []
    for scope, bank_set in scopes.items():
        for period, (first, last) in windows.items():
            win = pl.col("bank").is_in(bank_set) & pl.col("day").is_between(first, last)
            d, d_candidates = frame.filter(win), candidates.filter(win)
            meta = {"scope": scope, "period": period}
            for k in CAPS:
                for seed in (*SEEDS, "all"):
                    scores.extend(view_metrics(d, d_candidates, k, seed, meta))
                    pairs.extend(compare(d, k, seed, {**meta, "cohort": "all"}))
                for cohort, expr in (("ACH", pl.col("payment") == "ACH"),
                                     ("non_ACH", ~pl.col("payment").is_in(["ACH", "UNKNOWN"])),
                                     ("short_history", pl.col("min_local_prior") <= 5)):
                    filtered = d.filter(expr)
                    if not filtered.is_empty():
                        pairs.extend(compare(filtered, k, "all", {**meta, "cohort": cohort}))
            for model in MODELS:
                for seed in SEEDS:
                    sequence = np.sort(ranks(d, model, seed))
                    for target in (.65, .70, .75, .80, .90, .95):
                        required = int(np.ceil(len(sequence) * target))
                        cap = int(sequence[required - 1])
                        actual = int(np.minimum(d_candidates["candidates"].to_numpy(), cap).sum())
                        budgets.append({**meta, "model": model, "seed": seed, "target_pooled_recall": target,
                                        "daily_cap_needed": cap, "reviews_at_cap": actual})

    for bank in sorted(frame["bank"].unique()):
        positive, available = (f.filter(pl.col("bank") == bank) for f in (frame, candidates))
        for k in CAPS:
            for seed in (*SEEDS, "all"):
                by_bank.extend(view_metrics(positive, available, k, seed, {"bank": bank, "period": "09-09_to_18"}))
    cases = []
    for seed in SEEDS:
        for r in frame.filter((pl.col(f"rank_gine_{seed}") <= 50) != (pl.col(f"rank_gan_{seed}") <= 50)).to_dicts():
            cases.append({"bank": r["bank"], "tx_id": r["tx_id"], "day": r["day"], "seed": seed,
                          "payment": r["payment"], "min_local_prior": r["min_local_prior"],
                          **{f"rank_{m}": r[f"rank_{m}_{seed}"] for m in MODELS}})
    write(args.output / "budget_recall.csv", scores)
    write(args.output / "paired_budget_discovery.csv", pairs)
    write(args.output / "equal_recall_review_cost.csv", budgets)
    write(args.output / "bank_recall.csv", by_bank)
    write(args.output / "gine_gan_changed_at_50.csv", cases)


if __name__ == "__main__":
    main()
