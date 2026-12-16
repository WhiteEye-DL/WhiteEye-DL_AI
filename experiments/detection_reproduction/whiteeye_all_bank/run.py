"""Train four models on the common all-bank data. Score 001, 012 and 070 separately."""

import argparse
import hashlib
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, f1_score
import torch
from torch.nn import functional as F

from experiments.bank_detection.evaluation import best_f1_threshold, selected_mask, tie_sensitivity
from experiments.bank_detection.graph import GraphEncoder
from experiments.bank_detection.storage import Progress, atomic, checksum, identity, read_json, save_json, torch_progress

from .data import TARGET_BANKS, prepare


MODELS = ('lightgbm', 'gat', 'gine', 'gine_gan')


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('raw', 'group-train', 'group-val', 'output', 'local'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--models', choices=MODELS, nargs='+', default=list(MODELS))
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--device', choices=('t4', 'cpu'), default='t4')
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--fanout', type=int, nargs=2, default=[12, 6])
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--patience', type=int, default=2, help='Stop after this many GNN epochs without validation improvement.')
    parser.add_argument('--trees', type=int, default=300)
    parser.add_argument('--gan-epochs', type=int, default=24)
    parser.add_argument('--head-epochs', type=int, default=8)
    parser.add_argument('--head-steps', type=int, default=96)
    parser.add_argument('--head-negatives', type=int, default=80_000,
                        help='Sampled view rows encoded for GAN head, in addition to all training positives.')
    parser.add_argument('--k', type=int, default=500)
    parser.add_argument('--extend-from', type=Path, help='Read a completed all-bank GINe run to continue it.')
    parser.add_argument('--restart-from-epoch-one', action='store_true',
                        help='Use the reference run configuration and cache without importing its weights.')
    parser.add_argument('--record-train-ap', action='store_true', help='Save and plot AP on the fixed original training sample.')
    parser.add_argument('--reuse-cache', type=Path, help='Read a matching cache from an earlier run if present.')
    parser.add_argument('--train-ap-size', type=int, default=20_000, help='Maximum fixed training observations per evaluation bank.')
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds) or len(set(args.models)) != len(args.models):
        parser.error('Use different nonnegative seeds and distinct model names.')
    if min(args.batch, *args.fanout, args.epochs, args.trees, args.gan_epochs, args.head_epochs,
           args.head_steps, args.head_negatives, args.k, args.train_ap_size, args.patience) < 1:
        parser.error('Training budgets and fanout must be positive.')
    if args.extend_from and (args.models != ['gine'] or args.prepare_only):
        parser.error('--extend-from requires --models gine.')
    if args.restart_from_epoch_one and not args.extend_from:
        parser.error('--restart-from-epoch-one requires --extend-from.')
    if args.extend_from:
        args.record_train_ap = True
    if args.record_train_ap and args.prepare_only:
        parser.error('--record-train-ap requires model training.')
    return args


def source_id():
    files = list(Path(__file__).parent.glob('*.py'))
    files.extend((Path(__file__).parents[1] / 'experiments/bank_detection').glob('*.py'))
    fingerprint = hashlib.sha256()
    for path in sorted(files):
        fingerprint.update(checksum(path).encode())
    return fingerprint.hexdigest()


def metrics(data, rows, score, k, threshold=None):
    y, tx_id, day = (data.a[key][rows] for key in ('y', 'tx_id', 'day'))
    if len(rows) != len(score) or not np.isfinite(score).all() or not 0 < y.sum() < len(y):
        raise ValueError('Expected aligned finite predictions and both classes in the target bank.')
    if threshold is None:
        threshold = best_f1_threshold(y, score)
    found = selected_mask(score, tx_id, day, k)
    ties = tie_sensitivity(y, score, day, k)
    return {'AP': float(average_precision_score(y, score)), 'F1': float(f1_score(y, score >= threshold)),
            'threshold': float(threshold), 'rows': len(rows), 'positives': int(y.sum()), 'k_per_day': k,
            'reviewed': int(found.sum()), 'found': int(y[found].sum()), 'tie_expected_found': ties['expected_hits'],
            'day_found': {f'09-{d+1:02}': int(y[found & (day == d)].sum()) for d in np.unique(day)}}


def validation(data, predictor, k, curve=None):
    scores, losses = [], []
    for split in data.targets.values():
        rows = split['dev']
        logits = predictor(rows)
        scores.append(metrics(data, rows, logits, k))
        if curve is not None:
            losses.append(float(np.mean(np.logaddexp(0, (1 - 2 * data.a['y'][rows].astype(float)) * logits))))
    key = [float(np.mean([m['AP'] for m in scores])),
           float(np.mean([m['tie_expected_found'] / m['positives'] for m in scores]))]
    if curve is not None:
        curve['val_loss'] = float(np.mean(losses))
        curve['val_f1'] = float(np.mean([m['F1'] for m in scores]))
    return key


def epoch_measurement(data, predict, k, train_probe):
    row = train_probe(predict) if train_probe is not None else {}
    row['validation'] = validation(data, predict, k, row if train_probe is not None else None)
    return row


def record(data, predict, folder, k, seed, name):
    results = []
    for bank, splits in data.targets.items():
        bank_folder = folder / bank
        threshold = None
        for split in ('dev',):
            rows = splits[split]
            file = bank_folder / f'metrics_{split}.json'
            prediction = bank_folder / f'pred_{split}.parquet'
            if file.is_file() and prediction.is_file():
                result = read_json(file)
            else:
                start = time.monotonic()
                scores = predict(rows)
                result = metrics(data, rows, scores, k, threshold)
                result['prediction_seconds'] = time.monotonic() - start
                frame = pl.DataFrame({'tx_id': data.a['tx_id'][rows], 'day': data.a['day'][rows], 'score': scores})
                atomic(prediction, frame.write_parquet)
                save_json(file, result)
            threshold = result['threshold']
            results.append({'model': name, 'seed': seed, 'bank': bank, 'split': split,
                            **{key: value for key, value in result.items() if key != 'day_found'},
                            'found_09_06': result['day_found'].get('09-06'),
                            'found_09_07': result['day_found'].get('09-07'),
                            'found_09_08': result['day_found'].get('09-08')})
    return results


class GNN:
    def __init__(self, data, kind, args, seed, device):
        self.data, self.args, self.seed, self.device = data, args, seed, device
        torch.manual_seed(seed)
        width = 32
        self.model = GraphEncoder('gin' if kind == 'gine' else 'gat', 52 + sum(data.category_sizes),
                                  data.category_sizes, [None] * len(args.fanout), width, .28, True).to(device)

    def forward(self, rows, day, embedding=False):
        target = torch.as_tensor(self.data.tabular(rows, one_hot=True), device=self.device)
        graph = self.data.batch_graph(rows, day, self.args.fanout, self.seed, self.device)
        return self.model.encode(target, graph) if embedding else self.model(target, graph)

    @torch.inference_mode()
    def predict(self, rows, embedding=False):
        self.model.eval()
        out = np.empty((len(rows), 32) if embedding else len(rows), dtype=np.float32)
        day = self.data.a['day'][rows]
        for value in np.unique(day):
            index = np.flatnonzero(day == value)
            for begin in range(0, len(index), self.args.batch):
                batch = index[begin:begin + self.args.batch]
                out[batch] = self.forward(rows[batch], int(value), embedding).cpu().numpy()
        return out

    def batches(self, epoch):
        """Bank views mix inside a date batch, never inside a graph component."""
        rng = np.random.default_rng([self.seed, epoch])
        for day in rng.permutation(sorted(self.data.train_by_day)):
            shuffled = rng.permutation(self.data.train_by_day[day])
            for i in range(0, len(shuffled), self.args.batch):
                yield int(day), shuffled[i:i + self.args.batch]

    def fit(self, folder, train_probe=None, initial_checkpoint=None, initial_epoch=None):
        best = folder / 'best.pt'
        if best.is_file() and (folder / 'training.json').is_file():
            self.model.load_state_dict(torch.load(best, map_location='cpu', weights_only=True))
            return
        opt = torch.optim.AdamW(self.model.parameters(), lr=.0008, weight_decay=1e-4)
        checkpoint = torch_progress(folder / 'checkpoint')
        state = checkpoint.restore()
        imported = state is None and initial_checkpoint is not None
        if imported:
            state = torch_progress(initial_checkpoint).restore()
            if state is None or state['step'] != 0 or state['epoch'] != initial_epoch:
                raise ValueError('The original checkpoint must have completed its full epoch budget.')
        if state is None:
            state = {'epoch': 0, 'step': 0, 'best_epoch': 0, 'key': [-1., -1.], 'history': [], 'seconds': 0.}
        else:
            self.model.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            print(f'{folder.name} resumed at epoch {state["epoch"]+1}, batch {state["step"]}', flush=True)
        start = time.monotonic()

        def save():
            nonlocal start
            state['seconds'] += time.monotonic() - start
            checkpoint.save({**state, 'model': self.model.state_dict(), 'optimizer': opt.state_dict()})
            start = time.monotonic()

        if imported:
            # Earlier epoch weights were not archived. Evaluate the imported endpoint only.
            state['history'][-1].update(epoch_measurement(self.data, self.predict, self.args.k, train_probe))
            save()

        train = self.data.manifest['audit']
        positive_weight = min(64., np.sqrt((train['train_unique'] - train['train_positive_unique']) /
                                           train['train_positive_unique']))
        for epoch in range(state['epoch'], self.args.epochs):
            if epoch - state['best_epoch'] >= self.args.patience:
                break
            self.model.train()
            for step, (day, rows) in enumerate(self.batches(epoch)):
                if step < state['step']:
                    continue
                torch.manual_seed(self.seed + 1_000_003 * epoch + step)
                labels = torch.as_tensor(self.data.a['y'][rows], device=self.device, dtype=torch.float32)
                weights = torch.as_tensor(self.data.a['weight'][rows], device=self.device)
                pred = self.forward(rows, day)
                loss = F.binary_cross_entropy_with_logits(pred, labels, reduction='none')
                loss = (loss * weights * (1 + (positive_weight - 1) * labels)).sum() / weights.sum()
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite GNN training loss.')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.)
                opt.step()
                state['step'] = step + 1
                if state['step'] % 250 == 0 or time.monotonic() - start >= 75:
                    save()
            row = {'epoch': epoch + 1, **epoch_measurement(self.data, self.predict, self.args.k, train_probe)}
            key = row['validation']
            if key > state['key']:
                state.update(key=key, best_epoch=epoch+1,
                             best={name: value.detach().cpu().clone() for name, value in self.model.state_dict().items()})
            if train_probe is not None:
                atomic(folder / 'models_by_epoch' / f'epoch_{epoch+1:03d}.pt',
                       lambda p: torch.save(self.model.state_dict(), p))
            state['history'].append(row)
            state.update(epoch=epoch + 1, step=0)
            save()
            print(f'{folder.name} epoch {epoch+1}/{self.args.epochs} validation AP={key[0]:.6f}', flush=True)
        atomic(best, lambda p: torch.save(state['best'], p))
        save_json(folder / 'training.json', {k: state[k] for k in ('seconds', 'best_epoch', 'history', 'key')})
        self.model.load_state_dict(state['best'])


def train_lightgbm(data, folder, args, seed, train_probe=None):
    best_file = folder / 'best.txt'
    if best_file.is_file() and (folder / 'training.json').is_file():
        best = lgb.Booster(model_str=best_file.read_text(encoding='utf-8'))
        return lambda rows: best.predict(data.tabular(rows), raw_score=True, num_threads=4)
    params = {'objective': 'binary', 'learning_rate': .05, 'num_leaves': 31, 'min_data_in_leaf': 30,
              'lambda_l2': 10., 'seed': seed, 'num_threads': 4, 'verbosity': -1, 'force_col_wise': True,
              'deterministic': True}
    train = data.train
    matrix = data.tabular(train)
    dataset = lgb.Dataset(matrix, label=data.a['y'][train], weight=data.a['weight'][train],
                          categorical_feature=[0, 1, 2], free_raw_data=False)
    progress = Progress(folder / 'checkpoint', 'json', read_json, save_json)
    state = progress.restore() or {'trees': 0, 'best_tree': 0, 'key': [-1., -1.], 'history': [], 'seconds': 0.}
    while state['trees'] < args.trees and state['trees'] - state['best_tree'] < 80:
        start = time.monotonic()
        booster = lgb.Booster(model_str=state['current']) if state['trees'] else None
        updated = lgb.train(params, dataset, num_boost_round=min(20, args.trees-state['trees']),
                            init_model=booster, keep_training_booster=True)
        trees = updated.current_iteration()
        if trees <= state['trees'] and state['trees']:
            break
        row = {'trees': trees, **epoch_measurement(
            data, lambda rows: updated.predict(data.tabular(rows), raw_score=True, num_threads=4), args.k, train_probe)}
        key = row['validation']
        state.update(trees=trees, current=updated.model_to_string(), seconds=state['seconds']+time.monotonic()-start)
        if key > state['key']:
            state.update(key=key, best_tree=trees, best=state['current'])
        if train_probe is not None:
            atomic(folder / 'models_by_tree_count' / f'trees_{trees:04d}.txt',
                   lambda p: p.write_text(state['current'], encoding='utf-8'))
        state['history'].append(row)
        progress.save(state)
        print(f'LightGBM seed {seed}, {trees} trees, validation AP={key[0]:.6f}', flush=True)
        if not trees:
            break
    atomic(best_file, lambda p: p.write_bytes(state['best'].encode('utf-8')))
    save_json(folder / 'training.json', {k: state[k] for k in ('seconds', 'best_tree', 'history', 'key')})
    model = lgb.Booster(model_str=state['best'])
    return lambda rows: model.predict(data.tabular(rows), raw_score=True, num_threads=4)


def main():
    from .augment import train_gan_head

    args = arguments()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if not args.prepare_only and args.device == 't4' and not (
            torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)):
        raise RuntimeError('Use the connected Tesla T4 runtime.')
    device = torch.device('cpu' if args.device == 'cpu' or args.prepare_only else 'cuda')
    previous = None
    cache = args.output / 'cache'
    if args.reuse_cache and args.reuse_cache.is_dir():
        data_file = Path(__file__).with_name('data.py')
        expected = {'raw': checksum(args.raw), 'group_train': checksum(args.group_train),
                    'group_val': checksum(args.group_val), 'schema': 1, 'source': checksum(data_file),
                    'targets': list(TARGET_BANKS)}
        if (args.reuse_cache / identity(expected)[:16] / 'manifest.json').is_file():
            cache = args.reuse_cache
    if args.extend_from:
        if args.output.resolve().is_relative_to(args.extend_from.resolve().parents[1]):
            raise ValueError('Use a separate output directory outside the original experiment.')
        previous = read_json(args.extend_from / 'config.json')
        for name in ('device', 'batch', 'fanout', 'k'):
            if getattr(args, name) != previous[name]:
                raise ValueError(f'Match the original {name} setting when extending GINe.')
        if args.epochs <= previous['epochs']:
            raise ValueError('The extension must have a higher epoch budget than the original run.')
        original_cache = args.extend_from.parents[1] / 'cache'
        if (original_cache / previous['data_id'] / 'manifest.json').is_file():
            cache = original_cache
    data = prepare(args.raw, args.group_train, args.group_val, cache, args.local / 'data')
    print(f'{device} input audit {data.manifest["audit"]}', flush=True)
    if args.prepare_only:
        return
    config = {key: value for key, value in vars(args).items() if not isinstance(value, Path)
              and key not in {'seeds', 'models', 'prepare_only'}}
    config.update(data_id=data.manifest['data_id'], source=source_id())
    if previous:
        if config['data_id'] != previous['data_id']:
            raise ValueError('The extension inputs do not match the original run.')
        config['original_config_id'] = identity(previous)
    probe = None
    if args.record_train_ap:
        from .epoch_report import train_ap_probe, write_epoch_report

        probe, probe_metadata = train_ap_probe(data, args.train_ap_size)
    run = args.output / 'runs' / identity(config)[:16]
    save_json(run / 'config.json', config)
    save_json(run / 'data_audit.json', data.manifest['audit'])
    for seed in args.seeds:
        root = run / f'seed_{seed}'
        for name in MODELS:
            if name not in args.models and not (name == 'gine' and 'gine_gan' in args.models):
                continue
            folder = root / name
            if name == 'lightgbm':
                predict = train_lightgbm(data, folder, args, seed, probe)
            elif name in ('gat', 'gine'):
                network = GNN(data, name, args, seed, device)
                if previous and not args.restart_from_epoch_one:
                    original = args.extend_from / f'seed_{seed}' / name
                    if not (original / 'training.json').is_file():
                        raise FileNotFoundError(f'Completed training record is missing in {original}')
                    network.fit(folder, probe, original / 'checkpoint', previous['epochs'])
                elif args.record_train_ap:
                    network.fit(folder, probe)
                else:
                    network.fit(folder)
                predict = network.predict
            else:
                predict = train_gan_head(network, data, folder, root / 'gine', args, seed, device, probe)
            if probe is not None:
                write_epoch_report(folder, seed, name, probe_metadata)
            result = record(data, predict, folder, args.k, seed, name)
            atomic(folder / 'results.csv', pl.DataFrame(result).write_csv)
            reports = [pl.read_csv(path, schema_overrides={'bank': pl.String})
                       for path in sorted(run.glob('seed_*/*/results.csv'))]
            total = pl.concat(reports, how='vertical_relaxed').sort('split', 'bank', 'seed', 'model')
            atomic(run / 'results_by_bank_and_seed.csv', total.write_csv)
            print(total.filter((pl.col('split') == 'dev') & (pl.col('seed') == seed) & (pl.col('model') == name))
                  .select('model', 'seed', 'bank', 'AP', 'F1', 'found'), flush=True)
            del predict
            if name == 'gat' or (name == 'gine' and 'gine_gan' not in args.models) or name == 'gine_gan':
                del network
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
    print(f'Full results: {run / "results_by_bank_and_seed.csv"}', flush=True)


if __name__ == '__main__':
    main()
