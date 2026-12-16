"""Fixed training AP probes and a presentation-ready epoch selection figure."""

import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, f1_score

from experiments.bank_detection.evaluation import best_f1_threshold
from experiments.bank_detection.storage import atomic, read_json, save_json


def train_ap_probe(data, cap):
    rng = np.random.default_rng(20221214)
    samples, metadata = {}, {}
    for bank, code in sorted(data.manifest['target_codes'].items()):
        bank_rows = data.train[data.a['view'][data.train] == code]
        positive = bank_rows[data.a['y'][bank_rows] == 1]
        negative = bank_rows[data.a['y'][bank_rows] == 0]
        if not len(positive) or not len(negative) or cap < 2:
            raise ValueError(f'Training AP needs both classes for bank {bank} and a sample cap of at least 2.')
        size = min(cap, len(bank_rows))
        n_pos = min(len(positive), size - 1, max(1, size - len(negative), round(size * len(positive) / len(bank_rows))))
        rows = np.sort(np.concatenate((rng.choice(positive, n_pos, replace=False),
                                       rng.choice(negative, size - n_pos, replace=False))))
        samples[bank] = rows
        metadata[bank] = {'rows': size, 'positives': n_pos, 'eligible_rows': len(bank_rows),
                          'eligible_positives': len(positive)}

    def score(predict):
        ap, f1, losses = [], [], []
        for rows in samples.values():
            labels, logits = data.a['y'][rows], predict(rows)
            ap.append(average_precision_score(labels, logits))
            f1.append(f1_score(labels, logits >= best_f1_threshold(labels, logits)))
            losses.append(np.mean(np.logaddexp(0, (1 - 2 * labels.astype(float)) * logits)))
        return {'train_ap': float(np.mean(ap)), 'train_f1': float(np.mean(f1)), 'train_loss': float(np.mean(losses))}

    return score, {'sample_seed': 20221214, 'max_per_bank': cap, 'banks': metadata}


def write_epoch_report(folder, seed, model, probe):
    record = read_json(folder / 'training.json')
    step = 'trees' if model == 'lightgbm' else 'epoch'
    best = record['best_tree' if step == 'trees' else 'best_epoch']
    rows = [{step: h[step], 'train_ap': h.get('train_ap'), 'val_ap': h['validation'][0],
             'train_f1': h.get('train_f1'), 'val_f1': h.get('val_f1'),
             'train_loss': h.get('train_loss'), 'val_loss': h.get('val_loss'),
             'selected': h[step] == best} for h in record['history']]

    def write_csv(path):
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    atomic(folder / 'learning_curves.csv', write_csv)
    save_json(folder / 'train_ap_sample.json', probe)
    selected = next(row for row in rows if row['selected'])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout='constrained')
    title = {'lightgbm': 'LightGBM', 'gine_gan': 'GINe + GAN head', 'gine': 'GINe', 'gat': 'GAT'}[model]
    fig.suptitle(f'All-bank {title} · seed {seed} · selected {step} {best} (Val AP {selected["val_ap"]:.5f})')
    fig.supxlabel('Train: Sep 1–6  |  Val: Sep 7–8  |  F1 uses the best threshold of each split  |  Mean across 001, 012, 070')
    for ax, metric, ylabel in zip(axes, ('loss', 'ap', 'f1'), ('Binary log loss', 'Average precision', 'F1')):
        for split, label, color in [('train', 'Train', '#187867'), ('val', 'Val', '#155B9B')]:
            column = f'{split}_{metric}'
            available = [row for row in rows if row[column] is not None]
            ax.plot([row[step] for row in available], [row[column] for row in available], 'o-', color=color,
                    markersize=4, linewidth=1.6, label=label)
        ax.axvline(best, color='#155B9B', linestyle='--', alpha=.5)
        if selected[f'val_{metric}'] is not None:
            ax.scatter([best], [selected[f'val_{metric}']], s=85, color='#155B9B', edgecolors='white', zorder=4)
        ax.set(xlabel='Trees' if step == 'trees' else 'Epoch', ylabel=ylabel)
        ax.grid(axis='y', color='#DFE7EF')
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(loc='best', frameon=False)
    for file_type in ('png', 'pdf'):
        atomic(folder / f'learning_curves.{file_type}', lambda path: fig.savefig(path, format=file_type, dpi=200))
    plt.close(fig)
