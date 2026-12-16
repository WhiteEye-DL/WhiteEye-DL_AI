"""Run WhiteEye follow-up validation against the fixed 12-epoch main experiment."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from sklearn.neighbors import NearestNeighbors
from torch import nn
from torch.nn import functional as F

from analysis import (bank_metrics, component_outputs, from_main, rank_outputs,
                      rank_rows, transaction_context, write_csv)
from experiments.bank_detection.storage import atomic, checksum, identity, read_json, save_json, torch_progress
from whiteeye_all_bank.augment import (ConservativeHead, PositiveSupport, cached_embeddings,
                                       embedding_training_rows, make_positive)
from whiteeye_all_bank.data import BankViews, TARGET_BANKS, prepare
from whiteeye_all_bank.run import GNN, source_id, validation


MAIN_ID = '3ae574ead72a8510'
SEEDS = (42, 43, 44)


def aligned_embeddings(network, data, rows, existing, output):
    digest = hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()[:16]
    vectors = []
    for start in range(0, len(rows), 4096):
        selected = rows[start:start + 4096]
        path = existing / digest / f'{start:08}.npz'
        if path.is_file():
            with np.load(path, allow_pickle=False) as store:
                block = store['vectors']
                if (not np.array_equal(store['rows'], selected) or
                    not np.array_equal(store['ids'], data.a['tx_id'][selected]) or
                    block.shape != (len(selected), 32) or not np.isfinite(block).all()):
                    raise ValueError(f'Main embedding block is invalid: {path}')
        else:
            block = cached_embeddings(network, data, selected, output)
        vectors.append(block)
    return np.concatenate(vectors)


def support_rows(data, rows, embedding, support):
    """Recover the input row for each PositiveSupport anchor in its existing order."""
    y = data.a['y'][rows].astype(bool)
    payment, tx = data.a['category'][rows, -1], data.a['tx_id'][rows]
    indices = []
    for code, (center, scale, _, _, _) in support.groups.items():
        pos = np.flatnonzero(y & (payment == code))
        normalized = (embedding[pos] - center) / scale
        neighbors = NearestNeighbors(n_neighbors=min(10, len(pos))).fit(normalized).kneighbors(normalized)[1]
        indices.extend(pos[(tx[pos[neighbors]] != tx[pos, None]).any(axis=1)])
    indices = np.asarray(indices, dtype=np.int64)
    if not np.array_equal(embedding[indices], support.real) or not np.array_equal(payment[indices], support.pay):
        raise ValueError('The anchor row mapping differs from the original support order.')
    return indices


def generator_state(folder, epoch):
    epoch_file = folder / 'gan_models_by_epoch' / f'epoch_{epoch:03d}.pt'
    if epoch_file.is_file():
        return torch.load(epoch_file, map_location='cpu', weights_only=True)['generator']
    state = torch_progress(folder / 'generator_checkpoint').restore()
    if state is None or state['epoch'] != epoch:
        raise FileNotFoundError(f'Missing the final GAN epoch {epoch} in {folder}')
    return state['generator']


def distances(support, proposed, indices):
    nearest = np.empty((len(indices), 2), np.float64)
    radius = np.empty(len(indices), np.float64)
    for code in np.unique(support.pay[indices]):
        selected = np.flatnonzero(support.pay[indices] == code)
        center, scale, cutoff, positive, normal = support.groups[int(code)]
        values = (proposed[selected] - center) / scale
        nearest[selected, 0] = positive.kneighbors(values)[0][:, 0]
        nearest[selected, 1] = normal.kneighbors(values)[0][:, 0]
        radius[selected] = cutoff
    return nearest, radius


def quality_rows(data, train_rows, embedding, support, indices, anchors, keep, chosen, nearest, radius, seed):
    payment = data.a['category'][train_rows, -1]
    labels = data.a['y'][train_rows]
    rng = np.random.default_rng(seed + 519)
    used = np.zeros(len(indices), dtype=bool)
    used[chosen] = True
    kind = np.where(used, 'generated_used', np.where(keep, 'passed_not_used', 'generated_rejected'))
    bank = data.a['view'][train_rows[anchors[indices]]]
    rows = [{'seed': seed, 'kind': str(kind[i]), 'payment_code': int(support.pay[indices[i]]),
             'anchor_bank_code': int(bank[i]), 'nearest_positive': float(nearest[i, 0]),
             'nearest_normal': float(nearest[i, 1]), 'support_radius': float(radius[i])}
            for i in range(len(indices))]
    for code, (center, scale, cutoff, pos_index, neg_index) in support.groups.items():
        for label, name in ((1, 'real_positive'), (0, 'real_normal')):
            eligible = np.flatnonzero((labels == label) & (payment == code))
            sample = rng.choice(eligible, min(1000, len(eligible)), replace=False)
            x = (embedding[sample] - center)/scale
            # In-class distance excludes the query observation itself.
            dp = pos_index.kneighbors(x, n_neighbors=2 if label else 1)[0][:, -1]
            dn = neg_index.kneighbors(x, n_neighbors=1 if label else 2)[0][:, -1]
            rows.extend({'seed': seed, 'kind': name, 'payment_code': code,
                         'anchor_bank_code': int(data.a['view'][train_rows[row]]),
                         'nearest_positive': float(p), 'nearest_normal': float(n), 'support_radius': cutoff}
                        for row, p, n in zip(sample, dp, dn))
    return pl.DataFrame(rows)


def replay_generator(data, rows, embedding, classifier, args, seed, device, original, out):
    weight = classifier.weight.detach().cpu().numpy().reshape(-1)
    bias = float(classifier.bias.detach().cpu())
    support = PositiveSupport(data, rows, embedding, weight, bias)
    width, conditions = support.width, support.conditions
    generator = nn.Sequential(nn.Linear(width+conditions+16, 64), nn.LeakyReLU(.2), nn.Linear(64, 4)).to(device)
    generator.load_state_dict(generator_state(original, args.gan_epochs))
    generator.eval()
    count = max(1, len(support.real)//2)
    rng = np.random.default_rng(seed + 117)
    torch.manual_seed(seed + 309)
    indices = rng.choice(len(support.real), size=count*12, p=support.probability)
    with torch.inference_mode():
        home, near, condition = support.pair_tensors(indices, device)
        proposed = make_positive(generator, home, near, condition).cpu().numpy()*support.scale[indices]+support.center[indices]
    keep = support.filter(proposed, indices)
    selected = np.flatnonzero(keep)
    if len(selected) > count:
        distance_to_frontier = np.abs(proposed @ weight + bias - support.cutoff[indices])
        weights = 1. / (.25 + distance_to_frontier[selected])
        selected = rng.choice(selected, count, replace=False, p=weights/weights.sum())
    saved_generation = read_json(original / 'generation.json')
    with np.load(original / 'generated.npz', allow_pickle=False) as saved:
        saved_vectors, saved_payment = saved['vectors'], saved['payment']
    observed = {'anchors': len(support.real), 'proposed': len(proposed), 'passed_support': int(keep.sum()),
                'used': len(selected)}
    if (any(saved_generation[key] != val for key, val in observed.items()) or
        not np.array_equal(saved_payment, support.pay[indices[selected]]) or
        proposed[selected].shape != saved_vectors.shape or
        not np.allclose(proposed[selected], saved_vectors, rtol=2e-5, atol=2e-5)):
        raise ValueError('GAN replay differs from archived D. Use the original device, seed and package; do not match C by guesswork.')
    if not len(selected):
        raise ValueError('No accepted GAN vectors: C–D is not identifiable for this seed.')
    save_json(out / 'generation_audit.json', {**observed, 'pass_rate': observed['passed_support']/len(proposed),
                                               'replayed_and_verified': True})
    anchors = support_rows(data, rows, embedding, support)
    matched = anchors[indices[selected]]
    write_csv(out / 'matched_anchor_rows.csv', pl.DataFrame({'seed': seed, 'tx_id': data.a['tx_id'][rows[matched]],
             'view_bank_code': data.a['view'][rows[matched]], 'payment_code': saved_payment,
             'frozen_gine_logit': support.anchor_score[indices[selected]],
             'hard_normal_frontier': support.cutoff[indices[selected]],
             'below_frontier': support.anchor_score[indices[selected]] < support.cutoff[indices[selected]]}))
    vocab = data.manifest['vocabulary']['payment_format']
    inverse_bank = {code: bank for bank, code in data.manifest['target_codes'].items()}
    composition = pl.DataFrame({'anchor_bank_code': data.a['view'][rows[matched]], 'payment_code': saved_payment})
    composition = composition.group_by('anchor_bank_code', 'payment_code').len(name='extra_per_condition')
    write_csv(out / 'augmentation_composition.csv', composition.with_columns(
        pl.col('anchor_bank_code').replace_strict(inverse_bank, default=None).alias('target_bank_if_applicable'),
        pl.col('payment_code').replace_strict({i+1: label for i, label in enumerate(vocab)}, default='unseen').alias('payment')))
    nearest, radius = distances(support, proposed, indices)
    quality = quality_rows(data, rows, embedding, support, indices, anchors, keep, selected, nearest, radius, seed)
    return embedding[matched], saved_payment, quality


def head_predict(head, vectors, device):
    head.eval()
    with torch.inference_mode():
        return np.concatenate([head(torch.as_tensor(part, device=device))[0].cpu().numpy()
                               for part in np.array_split(vectors, len(vectors)//8192 + 1)])


def state_copy(head):
    return {name: value.detach().cpu().clone() for name, value in head.state_dict().items()}


def fit_comparator(mode, data, rows, train, vectors, original_head, extra, payment, args, epochs, seed, device, out):
    torch.manual_seed(seed+216)
    head = ConservativeHead(original_head).to(device)
    weight, bias = head.weight.cpu().numpy(), float(head.bias)
    y = data.a['y'][rows]
    pos, neg = np.flatnonzero(y), np.flatnonzero(y == 0)
    pos_weight = data.a['weight'][rows[pos]].astype(float)
    pos_weight /= pos_weight.sum()
    pay = data.a['category'][rows[neg], -1]
    normal_score = train[neg] @ weight + bias
    hard = {}
    for code in np.unique(payment):
        j = np.flatnonzero(pay == code)
        hard[int(code)] = neg[j[normal_score[j] >= np.quantile(normal_score[j], .9)]]
    optimizer = torch.optim.AdamW(head.delta.parameters(), lr=.001, weight_decay=1e-3)
    progress = torch_progress(out / 'checkpoint')
    state = progress.restore()
    if state is None:
        baseline = validation(data, lambda sample: head_predict(head, vectors[int(sample[0])], device), args.k)
        state = {'epoch': 0, 'step': 0, 'best': None, 'key': [-1., -1.], 'best_epoch': None,
                 'baseline': baseline, 'history': []}
    else:
        head.load_state_dict(state['head'])
        optimizer.load_state_dict(state['optimizer'])

    def save():
        progress.save({**state, 'head': state_copy(head), 'optimizer': optimizer.state_dict()})

    target = torch.cat((torch.zeros(256, device=device), torch.ones(16, device=device)))
    for epoch in range(state['epoch'], epochs):
        head.train()
        for step in range(state['step'], args.head_steps):
            rng = np.random.default_rng([seed, epoch, step])
            positives = rng.choice(pos, 16, p=pos_weight)
            chosen = rng.integers(len(extra), size=8)
            rivals = np.concatenate([rng.choice(hard[int(code)], 16) for code in payment[chosen]])
            negatives = np.r_[rng.choice(neg, 128), rivals]
            score, correction = head(torch.as_tensor(train[np.r_[negatives, positives]], device=device))
            if mode == 'B':
                anchor = score[256:264]
            else:
                anchor = head(torch.as_tensor(extra[chosen], device=device))[0]
            loss = (F.binary_cross_entropy_with_logits(score, target) +
                    .15*F.softplus(score[128:256].reshape(8, 16) - anchor[:, None] + .15).mean() +
                    .25*correction.square().mean())
            if not torch.isfinite(loss):
                raise ValueError('Invalid calibration loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            state['step'] = step+1
            if state['step'] % 25 == 0:
                save()
        key = validation(data, lambda sample: head_predict(head, vectors[int(sample[0])], device), args.k)
        if key > state['key']:
            state.update(best=state_copy(head), best_epoch=epoch+1, key=key)
        state['history'].append({'epoch': epoch+1, 'validation': key})
        state.update(epoch=epoch+1, step=0)
        save()
    adopted = state['key'] > state['baseline']
    atomic(out / 'best_diagnostic.pt', lambda p: torch.save(state['best'], p))
    save_json(out / 'training.json', {**{k: state[k] for k in ('key', 'history', 'baseline', 'best_epoch')},
                                          'adopted': adopted, 'updates': epochs*args.head_steps})
    head.load_state_dict(state['best'])
    return head, adopted, state['best_epoch']


def predictions(data, model, directory):
    return {bank: {split: from_main(directory / model, bank, split, data, rows) for split, rows in parts.items()}
            for bank, parts in data.targets.items()}


def scores_from_head(head, data, vectors, device):
    return {bank: {split: head_predict(head, vectors[int(rows[0])], device) for split, rows in parts.items()}
            for bank, parts in data.targets.items()}


def component_seed(data, args, seed, device, main, out, baseline, gan_log):
    root = main / f'seed_{seed}'
    encoder_file = root / 'gine/best.pt'
    original = root / 'gine_gan'
    fingerprint = checksum(encoder_file)
    if fingerprint != read_json(original / 'encoder.json')['checkpoint_sha256']:
        raise ValueError('GAN and baseline GINe checkpoints are different.')
    if args.source != source_id():
        raise ValueError('Source fingerprint does not match the main run. Use its exact code ZIP.')
    network = GNN(data, 'gine', args, seed, device)
    network.model.load_state_dict(torch.load(encoder_file, map_location='cpu', weights_only=True))
    network.model.requires_grad_(False).eval()
    existing = original / 'embeddings' / fingerprint[:16]
    new = out / 'embeddings' / fingerprint[:16]
    rows = embedding_training_rows(data, args.head_negatives, seed)
    train = aligned_embeddings(network, data, rows, existing, new)
    actual_epochs = [x for x in gan_log['history'] if x['epoch'] > 0]
    if not actual_epochs:
        raise ValueError('The archived D never trained a head; there is no matched head budget for B/C.')
    epochs = len(actual_epochs)
    if [x['epoch'] for x in actual_epochs] != list(range(1, epochs+1)):
        raise ValueError('D head epochs are incomplete.')
    classifier = network.model.classifier
    provenance = {'main_experiment': MAIN_ID, 'encoder_sha256': fingerprint, 'source': args.source,
                  'data_id': args.data_id, 'matched_head_epochs': epochs, 'head_steps': args.head_steps,
                  'gan_vectors_sha256': checksum(original / 'generated.npz'),
                  'followup_source': checksum(Path(__file__)), 'device': str(device)}
    provenance_file = out / 'provenance.json'
    if provenance_file.is_file() and read_json(provenance_file) != provenance:
        raise ValueError(f'Checkpoint provenance changed. Use a fresh output path for seed {seed}.')
    save_json(provenance_file, provenance)
    extra, payment, quality = replay_generator(data, rows, train, classifier, args, seed, device, original, out)
    vectors = {int(rows[0]): aligned_embeddings(network, data, rows, existing, new)
               for parts in data.targets.values() for rows in parts.values()}
    all_results = []
    for label in ('B', 'C'):
        head, adopted, epoch = fit_comparator(label, data, rows, train, vectors, classifier, extra, payment,
                                              args, epochs, seed, device, out / label)
        diagnostic = scores_from_head(head, data, vectors, device)
        for bank in data.targets:
            all_results += bank_metrics(data, diagnostic[bank], bank, seed, label, 'diagnostic', adopted, epoch)
            applied = diagnostic[bank] if adopted else baseline[bank]
            all_results += bank_metrics(data, applied, bank, seed, label, 'deployed', adopted, epoch if adopted else 0)
    best_epoch = max(actual_epochs, key=lambda x: x['validation'])['epoch']
    file = original / 'models_by_epoch' / f'epoch_{best_epoch:03d}.pt'
    if not file.is_file() and gan_log['best_epoch'] == best_epoch:
        file = original / 'best.pt'
    if not file.is_file() and best_epoch == epochs:
        progress = torch_progress(original / 'head_checkpoint').restore()
        stats = progress['head'] if progress and progress['epoch'] == epochs and progress['step'] == 0 else None
    else:
        stats = torch.load(file, map_location='cpu', weights_only=True) if file.is_file() else None
    if stats is not None:
        head = ConservativeHead(classifier).to(device)
        head.load_state_dict(stats)
        diagnostic = scores_from_head(head, data, vectors, device)
        for bank in data.targets:
            all_results += bank_metrics(data, diagnostic[bank], bank, seed, 'D', 'diagnostic', bool(gan_log['best_epoch']), best_epoch)
    save_json(out / 'comparison_audit.json', {'matched_head_epochs': epochs, 'updates_per_epoch': args.head_steps,
              'D_diagnostic_available': stats is not None, 'D_diagnostic_epoch': best_epoch,
              'D_main_adopted_epoch': gan_log['best_epoch'], 'encoder_sha256': fingerprint})
    return all_results, quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('main-run', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    for name in ('cache', 'inputs', 'scratch'):
        parser.add_argument(f'--{name}', type=Path)
    parser.add_argument('--mode', choices=('rank', 'both'), default='both')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    args.main_run, args.output = args.main_run.resolve(), args.output.resolve()
    blocked = args.main_run.parent.parent if args.main_run.parent.name == 'runs' else args.main_run
    if args.output.is_relative_to(blocked) or blocked.is_relative_to(args.output):
        parser.error('Choose a new output directory outside the original experiment.')
    config = SimpleNamespace(**read_json(args.main_run / 'config.json'))
    if identity(vars(config))[:16] != MAIN_ID:
        parser.error(f'This package is pinned to the main 12-epoch experiment {MAIN_ID}.')
    if args.cache and (args.cache / config.data_id / 'manifest.json').is_file():
        args.cache = args.cache / config.data_id
    if args.cache and (args.cache / 'manifest.json').is_file():
        data = BankViews(args.cache)
    elif args.inputs:
        data = prepare(args.inputs / 'HI-Small_Trans.csv', args.inputs / 'eval_train.parquet',
                       args.inputs / 'eval_val.parquet', args.output / 'cache',
                       args.scratch or args.output / 'work')
    else:
        parser.error('Give either a prepared cache folder or --inputs with the three original input files.')
    token = {key: data.manifest[key] for key in ('raw', 'group_train', 'group_val', 'schema', 'source', 'targets')}
    if data.manifest['data_id'] != config.data_id or identity(token)[:16] != config.data_id or set(data.targets) != set(TARGET_BANKS):
        raise ValueError('The chosen cache does not match the main data ID and bank scope.')
    torch.set_num_threads(min(6, torch.get_num_threads()))
    contexts = {bank: transaction_context(data, bank) for bank in sorted(data.targets)}
    comparisons, all_metrics, quality, errors, pairing = [], [], [], [], []
    for seed in SEEDS:
        root = args.main_run / f'seed_{seed}'
        base, d = (predictions(data, model, root) for model in ('gine', 'gine_gan'))
        adoption = read_json(root / 'gine_gan/training.json')
        print(f'Audited seed {seed}, D selected epoch {adoption["best_epoch"]}.', flush=True)
        for bank, parts in data.targets.items():
            for split, rows in parts.items():
                a_score, d_score = base[bank][split], d[bank][split]
                if not adoption['best_epoch'] and not np.allclose(a_score, d_score, rtol=1e-6, atol=1e-6):
                    raise ValueError('Deployed D materially differs from A despite the fallback flag.')
                pairing.append({'seed': seed, 'bank': bank, 'split': split, 'rows': len(rows),
                                'gan_adopted_epoch': adoption['best_epoch'],
                                'exactly_same_scores': np.array_equal(a_score, d_score),
                                'max_abs_score_delta': float(np.max(np.abs(a_score-d_score)))})
            comparisons += list(rank_rows(data, parts['compare'], base[bank]['compare'], d[bank]['compare'], contexts[bank], bank, seed))
            all_metrics += bank_metrics(data, base[bank], bank, seed, 'A', 'deployed', False, 0)
            all_metrics += bank_metrics(data, d[bank], bank, seed, 'D', 'deployed', bool(adoption['best_epoch']), adoption['best_epoch'])
    rank_outputs(args.output / 'rank_analysis', comparisons)
    write_csv(args.output / 'rank_analysis' / 'pairing_audit.csv', pairing)
    if args.mode == 'rank':
        print(f'Rank analysis completed: {args.output / "rank_analysis"}', flush=True)
        return
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA GPU unavailable. Rank outputs are saved; rerun both with GPU for GAN replay.')
    for seed in SEEDS:
        root = args.main_run / f'seed_{seed}'
        try:
            result, distances_frame = component_seed(data, config, seed, torch.device(args.device), args.main_run,
                args.output / 'components' / f'seed_{seed}', predictions(data, 'gine', root),
                read_json(root / 'gine_gan/training.json'))
            all_metrics.extend(result)
            quality.append(distances_frame)
        except (FileNotFoundError, ValueError) as exc:
            errors.append({'seed': seed, 'reason': str(exc)})
            print(f'Seed {seed}: controlled component conditions unavailable: {exc}', flush=True)
    component_outputs(args.output / 'components', all_metrics, quality)
    save_json(args.output / 'status.json', {'main_experiment': MAIN_ID, 'seeds': list(SEEDS), 'comparisons_blocked': errors})
    if errors:
        raise SystemExit('Rank outputs and available component results are saved. Read status.json for incomplete seeds.')
    print(f'All follow-up results: {args.output}', flush=True)


if __name__ == '__main__':
    main()
