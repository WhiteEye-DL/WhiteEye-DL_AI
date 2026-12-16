"""Evaluate group discovery and paired missed positives from saved daily ranks."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl


SEEDS = (42, 43, 44)
ARMS = ("gine", "real", "replica", "interpolation", "gan")
BUDGETS = (10, 20, 50, 100, 500)
SHOWCASE = {"001", "001267", "0213", "011", "012"}


def load_membership(raw, patterns):
    """Match all raw CSV fields and preserve group IDs when a transaction belongs to multiple groups."""
    member = defaultdict(set)
    types = {}
    current = None
    for line in patterns.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("BEGIN LAUNDERING ATTEMPT - "):
            if current is not None:
                raise ValueError("Nested laundering group in pattern file.")
            current = len(types)
            types[current] = line.split(" - ", 1)[1].split(":", 1)[0].strip()
        elif line.startswith("END LAUNDERING ATTEMPT - "):
            if current is None:
                raise ValueError("Unmatched laundering group end.")
            current = None
        elif line:
            row = tuple(next(csv.reader([line])))
            if current is None or len(row) != 11 or row[-1] != "1":
                raise ValueError("Unexpected record in the pattern file.")
            member[row].add(current)
    if current is not None:
        raise ValueError("Unclosed group in the pattern file.")
    matched = {}
    raw_used = set()
    group_first = {}
    with raw.open(encoding="utf-8-sig", newline="") as stream:
        records = csv.reader(stream)
        next(records)
        for tx_id, row in enumerate(records):
            if row[-1] == "1":
                key = tuple(row)
                if key in member:
                    if key in raw_used:
                        raise ValueError(f"Ambiguous pattern match for raw transaction {tx_id}.")
                    raw_used.add(key)
                    matched[tx_id] = tuple(sorted(member[key]))
                    day = int(row[0][8:10])
                    for group in matched[tx_id]:
                        group_first[group] = min(day, group_first.get(group, day))
    audit = {"pattern_groups": len(types), "pattern_unique_rows": len(member),
             "pattern_rows_matched": len(raw_used), "groups_matched": len(group_first),
             "matched_transactions_with_multiple_groups": sum(len(v) > 1 for v in matched.values())}
    return matched, group_first, types, audit


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def group_rows(frame, group_first, types, scope, period, seed, unit, budget):
    key = ["group_id"] if unit == "unique_group" else ["bank", "group_id"]
    origin = frame.group_by(key).agg(pl.col("day").min().alias("first_visible_day"))
    for arm in ARMS:
        first = (frame.filter(pl.col(f"rank_{arm}_{seed}") <= budget).group_by(key)
                 .agg(pl.col("day").min().alias(f"first_{arm}")))
        origin = origin.join(first, on=key, how="left", validate="1:1")
    for r in origin.to_dicts():
        first_day, gid = r["first_visible_day"], r["group_id"]
        yield {"scope": scope, "period": period, "unit": unit, "seed": seed, "K": budget,
               "group_id": gid, "bank": r.get("bank", ""), "pattern_type": types[gid],
               "first_in_source_day": group_first[gid], "first_visible_day": first_day,
               "previously_observed": group_first[gid] < 9,
               **{f"first_day_{arm}": r[f"first_{arm}"] for arm in ARMS},
               **{f"days_to_hit_{arm}": (r[f"first_{arm}"] - first_day
                                        if r[f"first_{arm}"] is not None else None) for arm in ARMS}}


def summarize_groups(rows):
    identifiers = ("scope", "period", "unit", "K")
    counts = defaultdict(list)
    for row in rows:
        counts[tuple(row[k] for k in identifiers)].append(row)
    summary = []
    for key, subset in sorted(counts.items()):
        for seed in (*SEEDS, "all"):
            s = subset if seed == "all" else [r for r in subset if r["seed"] == seed]
            for segment in ("all", "newly_observed"):
                t = s if segment == "all" else [r for r in s if not r["previously_observed"]]
                if not t:
                    continue
                for ref in ARMS[:-1]:
                    a = [r[f"first_day_{ref}"] for r in t]
                    b = [r["first_day_gan"] for r in t]
                    hits_a, hits_b = (sum(d is not None for d in x) for x in (a, b))
                    earlier = [p-q for p, q in zip(a, b) if p is not None and q is not None and p > q]
                    later = [q-p for p, q in zip(a, b) if p is not None and q is not None and p < q]
                    summary.append({**dict(zip(identifiers, key)), "seed": seed, "segment": segment,
                                    "reference": ref, "group_opportunities": len(t),
                                    "reference_found": hits_a, "gan_found": hits_b,
                                    "reference_coverage": hits_a / len(t), "gan_coverage": hits_b / len(t),
                                    "gan_only": sum(p is None and q is not None for p, q in zip(a, b)),
                                    "reference_only": sum(p is not None and q is None for p, q in zip(a, b)),
                                    "gan_earlier": len(earlier), "gan_later": len(later),
                                    "total_days_earlier": sum(earlier), "total_days_later": sum(later)})
    return summary


def summarize_misses(frame, scope, period):
    cohorts = {
        "all": pl.lit(True),
        "ACH": pl.col("payment") == "ACH",
        "non_ACH": ~pl.col("payment").is_in(["ACH", "UNKNOWN"]),
        "short_history": pl.col("min_local_prior") <= 1,
        "short_history_le5": pl.col("min_local_prior") <= 5,
        "no_prior_activity": pl.col("min_local_prior") == 0,
        "other_history": pl.col("min_local_prior") > 1,
        "labelled_group": pl.col("group_count") > 0,
        "ungrouped": pl.col("group_count") == 0,
    }
    for payment in frame["payment"].unique().sort():
        if payment not in ("ACH", "UNKNOWN"):
            cohorts[f"payment:{payment}"] = pl.col("payment") == payment
    for label, expr in cohorts.items():
        s = frame.filter(expr)
        if s.is_empty():
            continue
        for budget in BUDGETS:
            for ref in ARMS[:-1]:
                for seed in (*SEEDS, "all"):
                    seeds = SEEDS if seed == "all" else (seed,)
                    base = np.concatenate([s[f"rank_{ref}_{n}"].to_numpy() for n in seeds])
                    gan = np.concatenate([s[f"rank_gan_{n}"].to_numpy() for n in seeds])
                    a, b = base <= budget, gan <= budget
                    before, after = int(a.sum()), int(b.sum())
                    added, lost = int((~a & b).sum()), int((a & ~b).sum())
                    baseline_misses = base > budget
                    gain = base[baseline_misses] - gan[baseline_misses]
                    yield {"scope": scope, "period": period, "cohort": label, "K": budget,
                           "reference": ref, "seed": seed, "positive_opportunities": len(a),
                           "reference_found": before, "gan_found": after,
                           "reference_recall": before / len(a), "gan_recall": after / len(a),
                           "added": added, "lost": lost,
                           "median_rank_advance_among_reference_misses": float(np.median(gain)) if len(gain) else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "patterns", "ranks", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.ranks.glob("bank_*.parquet"))
    if len(files) != 24:
        raise ValueError(f"All 24 evaluated banks are required; found {len(files)}.")
    args.output.mkdir(parents=True, exist_ok=True)
    frame = pl.concat([pl.read_parquet(path) for path in files])
    matched, group_first, types, audit = load_membership(args.raw, args.patterns)
    expected = frame.select("bank", "tx_id").unique().height
    if expected != frame.height:
        raise ValueError("Duplicate bank and transaction in rank export.")
    groups = [list(matched.get(int(tx), ())) for tx in frame["tx_id"]]
    frame = frame.with_columns(pl.Series("group_ids", groups, dtype=pl.List(pl.Int64))).with_columns(
        pl.col("group_ids").list.len().alias("group_count"))
    audit.update(eval_bank_transaction_positives=frame.height,
                 eval_distinct_positives=frame["tx_id"].n_unique(),
                 eval_bank_transaction_grouped=frame.filter(pl.col("group_count") > 0).height)
    (args.output / "mapping_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    group_list, miss_list = [], []
    for scope, data in (("24_banks", frame), ("5_showcase_banks", frame.filter(pl.col("bank").is_in(SHOWCASE)))):
        for period, subset in (("09-09_to_18", data), ("09-09_to_10", data.filter(pl.col("day") <= 10))):
            assigned = subset.explode("group_ids").rename({"group_ids": "group_id"}).drop_nulls("group_id")
            for budget in BUDGETS:
                for seed in SEEDS:
                    for unit in ("bank_group", "unique_group"):
                        group_list.extend(group_rows(assigned, group_first, types, scope, period,
                                                     seed, unit, budget))
            miss_list.extend(summarize_misses(subset, scope, period))
    write(args.output / "group_event_days.csv", group_list)
    write(args.output / "group_coverage.csv", summarize_groups(group_list))
    write(args.output / "miss_cohorts.csv", miss_list)
    changes = []
    for seed in SEEDS:
        for ref in ARMS[:-1]:
            for budget in BUDGETS:
                a, b = pl.col(f"rank_{ref}_{seed}"), pl.col(f"rank_gan_{seed}")
                difference = (a <= budget) != (b <= budget)
                for r in frame.filter(difference).select("bank", "tx_id", "day", "payment", "min_local_prior",
                                                         "group_ids", a.alias("rank_ref"), b.alias("rank_gan")).to_dicts():
                    changes.append({"seed": seed, "reference": ref, "K": budget,
                                    "result": "added" if r["rank_gan"] <= budget else "lost", **r})
    write(args.output / "paired_review_changes.csv", changes)
    print(audit)


if __name__ == "__main__":
    main()
