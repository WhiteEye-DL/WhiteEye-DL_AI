"""Keep GINe fixed and test a bounded ranking correction with and without GAN."""

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archive", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--objective", choices=("pairwise", "balanced", "frontier"), default="pairwise")
    return parser.parse_args()


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def match_positive_controls(x, scores, real_pool, ids, generated, generated_pay, weight, bias):
    """Find real anomalies of the same payment type and nearly the same frozen score."""
    closest = np.empty(len(generated), dtype=np.int64)
    second = np.empty_like(closest)
    generated_score = generated @ weight + bias
    for code, pool in real_pool.items():
        order = pool[np.argsort(scores[pool], kind="stable")]
        ordered = scores[order]
        groups = np.flatnonzero(generated_pay == code)
        for j in groups:
            at = np.searchsorted(ordered, generated_score[j])
            near = order[max(0, at - 8):at + 8]
            near = near[np.argsort(np.abs(scores[near] - generated_score[j]), kind="stable")]
            closest[j] = near[0]
            distinct = near[ids[near] != ids[near[0]]]
            if not len(distinct):
                distinct = order[ids[order] != ids[near[0]]]
            if not len(distinct):
                raise ValueError("A generated payment group has fewer than two unique training positives.")
            second[j] = distinct[0]
    return x[closest], x[second], generated_score


def main():
    args = arguments()
    sys.path.insert(0, str(args.study.resolve()))
    from experiments.bank_detection.storage import atomic, checksum
    from whiteeye_all_bank import augment as gan
    from whiteeye_all_bank.data import BankViews
    from whiteeye_all_bank.run import GNN, metrics

    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    data = BankViews(args.cache)
    root = args.archive / "models"
    config = SimpleNamespace(**json.loads((root / "config_gnn.json").read_text()))
    device = torch.device(args.device)
    gin = GNN(data, "gine", config, args.seed, device)
    run = root / f"seed_{args.seed}"
    encoder = run / "gine/best.pt"
    expected = json.loads((run / "gine_gan/encoder.json").read_text())["checkpoint_sha256"]
    if checksum(encoder) != expected:
        raise ValueError("GINe does not match the archived GAN experiment.")
    gin.model.load_state_dict(torch.load(encoder, map_location="cpu", weights_only=True))
    cache = args.output / "embeddings" / expected[:16] / data.manifest["data_id"]
    train = gan.embedding_training_rows(data, config.head_negatives, args.seed)
    print(f"Extract training embeddings for {len(train):,} rows on {device}", flush=True)
    x = gan.cached_embeddings(gin, data, train, cache)
    weight = gin.model.classifier.weight.detach().cpu().numpy().ravel()
    bias = float(gin.model.classifier.bias.detach().cpu())
    scores = x @ weight + bias
    targets = {}
    for bank, parts in data.targets.items():
        rows = parts["dev"]
        print(f"Extract validation embeddings for {bank}, {len(rows):,} rows", flush=True)
        v = gan.cached_embeddings(gin, data, rows, cache)
        old = pl.read_parquet(run / "gine" / bank / "pred_dev.parquet")
        np.testing.assert_array_equal(old["tx_id"].to_numpy(), data.a["tx_id"][rows])
        original = old["score"].to_numpy()
        np.testing.assert_allclose(v @ weight + bias, original, rtol=0, atol=1e-3)
        targets[bank] = (rows, torch.as_tensor(v, device=device), original)

    support = gan.PositiveSupport(data, train, x, weight, bias)
    generated, generated_pay = gan.generate(support, weight, bias, args.output,
                                            config.gan_epochs, args.seed, device)
    if not len(generated):
        raise ValueError("No synthetic positives passed the original training-only support check.")
    payment = data.a["category"][train, -1]
    positive = data.a["y"][train].astype(bool)
    true = np.flatnonzero(positive)
    pos_weights = data.a["weight"][train[true]].astype(np.float64)
    pos_weights /= pos_weights.sum()
    audit = data.manifest["audit"]
    positive_weight = min(64., np.sqrt(
        (audit["train_unique"] - audit["train_positive_unique"]) / audit["train_positive_unique"]))
    frontier = args.objective == "frontier"
    balanced = args.objective in ("balanced", "frontier")
    scale = .5 if frontier else 1. if balanced else .25
    # Real positive scores and synthetic positive scores face the same payment-specific normals.
    cutoff = {p: np.quantile(scores[(payment == p) & ~positive], .80) for p in np.unique(payment)}
    rival = {p: np.flatnonzero((payment == p) & ~positive & (scores >= cutoff[p]))
             for p in np.unique(payment)}
    all_negative = np.flatnonzero(~positive)
    easy = {p: np.flatnonzero((payment == p) & ~positive) for p in np.unique(generated_pay)}
    for code, rows in rival.items():
        if not len(rows):
            rival[code] = all_negative
    real_pool = {p: np.flatnonzero((payment == p) & positive) for p in np.unique(generated_pay)}
    arms = ("real", "replica", "interpolation", "gan") if frontier else ("real", "replica", "gan")
    if frontier:
        ids = data.a["tx_id"][train]
        replica, neighbor, fake_score = match_positive_controls(
            x, scores, real_pool, ids, generated, generated_pay, weight, bias)
        hard = {p: easy[p][scores[easy[p]] >= np.quantile(scores[easy[p]], .90)] for p in easy}
        center = {p: np.quantile(scores[easy[p]], .95) for p in easy}
        spread = {p: max(.1, float(np.subtract(*np.quantile(scores[easy[p]], [.75, .25])))) for p in easy}
        gap = np.abs(fake_score - np.array([center[p] for p in generated_pay]))
        density = 1 / (.25 + gap / np.array([spread[p] for p in generated_pay]))
        probability = density / density.sum()
        added_sets = {"replica": replica, "interpolation": (replica + neighbor) / 2, "gan": generated}
    print(f"Train fixed-encoder ranking head, original GAN provided {len(generated):,} embeddings",
          flush=True)
    results, curves = [], []
    for arm in arms:
        torch.manual_seed(args.seed + 216)
        head = gan.ConservativeHead(gin.model.classifier).to(device)
        optim = torch.optim.AdamW(head.delta.parameters(), lr=.001, weight_decay=1e-3)

        def inspect(epoch):
            predicted = {}
            for bank, (rows, vectors, original) in targets.items():
                with torch.inference_mode():
                    _, correction = head(vectors)
                # Keep the previously scored GINe logits exactly, including ties.
                predicted[bank] = original + scale * correction.cpu().numpy()
            vals = {b: average_precision_score(data.a["y"][targets[b][0]], s)
                    for b, s in predicted.items()}
            ap = float(np.mean(list(vals.values())))
            curves.append({"arm": arm, "epoch": epoch, "mean_ap": ap, **vals})
            return ap, predicted

        best, best_scores = inspect(0)
        best_epoch = 0
        chosen = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        for epoch in range(1, 21 if balanced else 9):
            if epoch - best_epoch > (5 if balanced else 4):
                break
            for step in range(config.head_steps if balanced else 64):
                rng = np.random.default_rng([args.seed, epoch - 1 if balanced else epoch, step])
                if balanced:
                    tp = rng.choice(true, 16, p=pos_weights)
                    index = (rng.choice(len(generated), 8, p=probability) if frontier
                             else rng.integers(len(generated), size=8))
                    extra_pay = generated_pay[index]
                    if frontier:
                        extra_neg = np.concatenate([
                            np.r_[rng.choice(easy[p], 12), rng.choice(hard[p], 4)] for p in extra_pay
                        ])
                    else:
                        extra_neg = np.concatenate([rng.choice(easy[p], 16) for p in extra_pay])
                    tn = np.r_[rng.choice(all_negative, 128), extra_neg]
                    z, correction = head(torch.as_tensor(x[np.r_[tn, tp]], device=device))
                    if frontier:
                        z = z - .5 * correction
                    labels = torch.cat((torch.zeros(256, device=device), torch.ones(16, device=device)))
                    loss = F.binary_cross_entropy_with_logits(
                        z, labels, pos_weight=torch.tensor(positive_weight, device=device))
                    loss = loss * len(labels) / (256 + 16 * positive_weight)
                    loss = loss + .25 * correction.square().mean()
                    if arm != "real":
                        if frontier:
                            added = added_sets[arm][index]
                        else:
                            copies = np.array([rng.choice(real_pool[p]) for p in extra_pay])
                            added = generated[index] if arm == "gan" else x[copies]
                        fake, fake_correction = head(torch.as_tensor(added, device=device))
                        if frontier:
                            fake = fake - .5 * fake_correction
                        loss = loss + .15 * F.softplus(z[128:256].reshape(8, 16) - fake[:, None] + .15).mean()
                else:
                    tp = rng.choice(true, 24)
                    cp = payment[tp]
                    negatives = np.stack([rng.choice(rival[p], 8) for p in cp])
                    index = rng.integers(len(generated), size=8)
                    extra_pay = generated_pay[index]
                    extra_neg = np.stack([rng.choice(rival[p], 8) for p in extra_pay])
                    copies = np.array([rng.choice(real_pool[p]) for p in extra_pay])

                    def model(v):
                        base, correction = head(torch.as_tensor(v, device=device))
                        return base - .75 * correction, correction

                    pos_score, delta = model(x[tp])
                    neg_score, neg_delta = model(x[negatives.ravel()])
                    loss = F.softplus(neg_score.reshape(24, 8) - pos_score[:, None]).mean()
                    loss = loss + .25 * (delta.square().mean() + neg_delta.square().mean())
                    if arm != "real":
                        added = generated[index] if arm == "gan" else x[copies]
                        ps, _ = model(added)
                        ns, _ = model(x[extra_neg.ravel()])
                        loss = loss + .15 * F.softplus(ns.reshape(8, 8) - ps[:, None]).mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
            ap, predicted = inspect(epoch)
            if ap > best:
                best, best_epoch, best_scores = ap, epoch, predicted
                chosen = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        atomic(args.output / f"{args.objective}_{arm}_best.pt", lambda path: torch.save(chosen, path))
        for bank, (rows, vectors, original) in targets.items():
            for name, score, step in ((arm, best_scores[bank], best_epoch), ("gine", original, 0)):
                if name == "gine" and arm != "real":
                    continue
                stats = metrics(data, rows, score, 500)
                results.append({"arm": name, "seed": args.seed, "bank": bank, "best_epoch": step,
                                **{k: stats[k] for k in ("AP", "F1", "found", "positives")}})
        write_rows(args.output / f"{args.objective}_results.csv", results)
        write_rows(args.output / f"{args.objective}_curves.csv", curves)
        print(f"{args.objective} {arm} mean validation AP={best:.6f} selected epoch {best_epoch}", flush=True)
    (args.output / f"{args.objective}_setup.json").write_text(json.dumps({
        "seed": args.seed, "encoder_sha256": expected, "validation_days": [7, 8],
        "training_days": [1, 2, 3, 4, 5, 6], "data_id": data.manifest["data_id"],
        "correction_max_logit": .8 * scale, "gan_examples": len(generated),
        "arms": list(arms), "positive_weight": positive_weight,
        "sampling": "128 random, 96 matched random, 32 matched top-decile normals" if frontier else None,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
