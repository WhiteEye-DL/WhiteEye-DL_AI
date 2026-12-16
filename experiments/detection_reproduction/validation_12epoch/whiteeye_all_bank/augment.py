"""Use frozen GINe scores to generate difficult, locally plausible positive embeddings."""

import hashlib
import time

import numpy as np
from sklearn.neighbors import NearestNeighbors
import torch
from torch import nn
from torch.nn import functional as F

from experiments.bank_detection.storage import atomic, checksum, read_json, save_json, torch_progress


def cached_embeddings(network, data, rows, folder):
    """Save aligned embedding pieces to Drive and reuse finished pieces after a reset."""
    key = hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()[:16]
    blocks = []
    for start in range(0, len(rows), 4096):
        selected = rows[start:start+4096]
        path = folder / key / f'{start:08}.npz'
        if not path.is_file():
            vectors = network.predict(selected, embedding=True)

            def write(temp):
                with temp.open('wb') as stream:
                    np.savez(stream, rows=selected, ids=data.a['tx_id'][selected], vectors=vectors)

            if not np.isfinite(vectors).all():
                raise ValueError('Non-finite encoder embedding.')
            atomic(path, write)
        with np.load(path, allow_pickle=False) as archive:
            vectors = archive['vectors']
            if not np.array_equal(archive['rows'], selected) or not np.array_equal(archive['ids'], data.a['tx_id'][selected]):
                raise ValueError('Embeddings do not match the expected bank views and IDs.')
            if vectors.shape != (len(selected), 32) or not np.isfinite(vectors).all():
                raise ValueError('Invalid saved embeddings.')
            blocks.append(vectors)
    return np.concatenate(blocks)


def embedding_training_rows(data, budget, seed):
    train = data.train
    positive = train[data.a['y'][train] == 1]
    normal = train[data.a['y'][train] == 0]
    rng = np.random.default_rng(seed + 945)
    requested = min(budget, len(normal))
    pay = data.a['category'][normal, -1]
    types = np.unique(pay)
    quota = (requested // 2) // len(types)
    first = []
    for code in types:
        members = normal[pay == code]
        first.append(rng.choice(members, min(len(members), quota), replace=False))
    chosen = np.concatenate(first)
    rest = np.setdiff1d(normal, chosen, assume_unique=True)
    weights = data.a['weight'][rest].astype(np.float64)
    if requested > len(chosen):
        chosen = np.r_[chosen, rng.choice(rest, requested-len(chosen), replace=False, p=weights/weights.sum())]
    return np.sort(np.r_[positive, chosen])


class PositiveSupport:
    """Find nearby positive examples and the hard-normal score frontier in training only."""

    def __init__(self, data, rows, vectors, weight, bias):
        y = data.a['y'][rows].astype(bool)
        payment, bank = data.a['category'][rows, -1], data.a['view'][rows]
        ids, day = data.a['tx_id'][rows], data.a['day'][rows]
        all_score = vectors @ weight + bias
        keep, neighbors, cutoff = [], [], []
        self.groups = {}
        self.width, self.conditions = vectors.shape[1], data.category_sizes[-1]
        for code in sorted(np.unique(payment[y])):
            pos = np.flatnonzero(y & (payment == code))
            neg = np.flatnonzero(~y & (payment == code))
            if np.unique(ids[pos]).size < 5 or len(neg) < 5:
                continue
            origin = vectors[pos]
            center, scale = origin.mean(0), np.maximum(origin.std(0), .1)
            normalized = (origin-center) / scale
            group_tree = NearestNeighbors(n_neighbors=min(10, len(pos))).fit(normalized)
            distances, close = group_tree.kneighbors(normalized)
            near = np.zeros((len(pos), 4), dtype=np.int64)
            chosen = np.ones(len(pos), dtype=bool)
            for i, candidates in enumerate(close):
                permissible = candidates[ids[pos[candidates]] != ids[pos[i]]]
                if not len(permissible):
                    chosen[i] = False
                    continue
                own = permissible[bank[pos[permissible]] == bank[pos[i]]]
                order = np.r_[own, permissible[bank[pos[permissible]] != bank[pos[i]]]]
                near[i] = np.resize(order[:4], 4)
            # Normal frontier is a score proxy from sampled train negatives, never a validation threshold.
            high = float(np.quantile(all_score[neg], .95))
            frontiers = np.full(len(pos), high, dtype=np.float32)
            normal_index = {}
            for j in neg:
                normal_index.setdefault((bank[j], day[j]), []).append(j)
            for i, j in enumerate(pos):
                local = normal_index.get((bank[j], day[j]), [])
                if len(local) >= 40:
                    frontiers[i] = .5 * high + .5 * np.quantile(all_score[local], .95)
            used = np.flatnonzero(chosen)
            if not len(used):
                continue
            nearest_distinct = np.linalg.norm(normalized[used] - normalized[near[used, 0]], axis=1)
            radius = max(1e-5, float(np.quantile(nearest_distinct, .95)))
            self.groups[int(code)] = (center, scale, radius, NearestNeighbors(n_neighbors=1).fit(normalized),
                                      NearestNeighbors(n_neighbors=1).fit((vectors[neg]-center)/scale))
            keep.extend(pos[used])
            neighbors.extend(pos[near[used]])
            cutoff.extend(frontiers[used])
        if not keep:
            raise ValueError('No payment type contains enough distinct training positives for the GAN.')
        keep = np.asarray(keep)
        self.real = vectors[keep]
        self.near = vectors[np.asarray(neighbors)]
        self.pay = payment[keep].astype(np.int64)
        self.cutoff = np.asarray(cutoff, dtype=np.float32)
        self.anchor_score = all_score[keep]
        self.center = np.stack([self.groups[int(code)][0] for code in self.pay])
        self.scale = np.stack([self.groups[int(code)][1] for code in self.pay])
        # Under-ranked positives receive more anchors; view weights keep a raw transaction's total mass at one.
        hardness = 1 + 2*(self.anchor_score < self.cutoff) + np.exp(-np.abs(self.cutoff-self.anchor_score))
        p = hardness * data.a['weight'][rows[keep]].astype(np.float64)
        self.probability = p / p.sum()

    def pair_tensors(self, indices, device):
        scale, center = self.scale[indices], self.center[indices]
        anchor = (self.real[indices]-center)/scale
        nearby = (self.near[indices]-center[:, None, :])/scale[:, None, :]
        condition = F.one_hot(torch.as_tensor(self.pay[indices], device=device), self.conditions).float()
        return (torch.as_tensor(anchor, device=device), torch.as_tensor(nearby, device=device), condition)

    def filter(self, raw, index):
        keep = np.zeros(len(index), dtype=bool)
        for code in np.unique(self.pay[index]):
            rows = np.flatnonzero(self.pay[index] == code)
            center, scale, radius, positive, normal = self.groups[int(code)]
            sample = (raw[rows]-center)/scale
            dp = positive.kneighbors(sample)[0][:, 0]
            dn = normal.kneighbors(sample)[0][:, 0]
            keep[rows] = (dp <= radius) & (dp <= dn) & (dp > 1e-6)
        return keep


def make_positive(generator, anchor, near, condition):
    """Mix nearby true embeddings. The generator learns weights, with a fixed anchor floor."""
    noise = torch.randn(len(anchor), 16, device=anchor.device)
    mixture = generator(torch.cat((anchor, condition, noise), dim=1)).softmax(1)
    return .35 * anchor + .65 * (near * mixture.unsqueeze(-1)).sum(1)


def generate(support, weight, bias, folder, epochs, seed, device, save_epochs=False):
    result = folder / 'generated.npz'
    if result.is_file() and (folder / 'generation.json').is_file():
        with np.load(result, allow_pickle=False) as saved:
            values, payment = saved['vectors'], saved['payment']
        if values.shape != (len(payment), support.width) or not np.isfinite(values).all():
            raise ValueError('Invalid generated embeddings.')
        return values, payment
    torch.manual_seed(seed + 17)
    width, cond = support.width, support.conditions
    generator = nn.Sequential(nn.Linear(width+cond+16, 64), nn.LeakyReLU(.2), nn.Linear(64, 4)).to(device)
    critic = nn.Sequential(nn.Linear(2*width+cond, 64), nn.LeakyReLU(.2), nn.Linear(64, 1)).to(device)
    gen_opt = torch.optim.Adam(generator.parameters(), lr=3e-4, betas=(.5, .9))
    crit_opt = torch.optim.Adam(critic.parameters(), lr=3e-4, betas=(.5, .9))
    checkpoint = torch_progress(folder / 'generator_checkpoint')
    state = checkpoint.restore()
    if state is None:
        state = {'epoch': 0, 'history': []}
    else:
        generator.load_state_dict(state['generator'])
        critic.load_state_dict(state['critic'])
        gen_opt.load_state_dict(state['g_opt'])
        crit_opt.load_state_dict(state['c_opt'])
    coef = torch.as_tensor(weight, device=device)
    for epoch in range(state['epoch'], epochs):
        rng = np.random.default_rng([seed, epoch, 237])
        torch.manual_seed(seed + epoch * 7919)
        epoch_loss = []
        for _ in range(20):
            idx = rng.choice(len(support.real), size=96, p=support.probability)
            home, near, conds = support.pair_tensors(idx, device)
            context = torch.cat((home, conds), dim=1)
            real = near[torch.arange(len(home), device=device), torch.randint(4, (len(home),), device=device)]
            fake = make_positive(generator, home, near, conds)
            mix = torch.rand((len(real), 1), device=device)
            middle = (mix*real + (1-mix)*fake.detach()).requires_grad_(True)
            grad, = torch.autograd.grad(critic(torch.cat((middle, context), dim=1)).sum(), middle, create_graph=True)
            c_loss = (critic(torch.cat((fake.detach(), context), dim=1)).mean() -
                      critic(torch.cat((real, context), dim=1)).mean() + 10*(grad.norm(dim=1)-1).square().mean())
            crit_opt.zero_grad(set_to_none=True)
            c_loss.backward()
            crit_opt.step()
            critic.requires_grad_(False)
            raw = fake * torch.as_tensor(support.scale[idx], device=device) + torch.as_tensor(support.center[idx], device=device)
            logit = raw @ coef + bias
            cutoff = torch.as_tensor(support.cutoff[idx], device=device)
            # Encourage realistic but difficult cases around the frozen model's hard-normal frontier.
            g_loss = -critic(torch.cat((fake, context), dim=1)).mean() + .35*F.smooth_l1_loss(logit, cutoff-.20)
            if not torch.isfinite(c_loss) or not torch.isfinite(g_loss):
                raise RuntimeError('Non-finite conditional GAN loss.')
            gen_opt.zero_grad(set_to_none=True)
            g_loss.backward()
            gen_opt.step()
            critic.requires_grad_(True)
            epoch_loss.append((float(g_loss.detach()), float(c_loss.detach())))
        state['history'].append({'epoch': epoch+1, 'loss': np.mean(epoch_loss, axis=0).tolist()})
        state.update(epoch=epoch+1, generator=generator.state_dict(), critic=critic.state_dict(),
                     g_opt=gen_opt.state_dict(), c_opt=crit_opt.state_dict())
        if save_epochs:
            atomic(folder / 'gan_models_by_epoch' / f'epoch_{epoch+1:03d}.pt',
                   lambda p: torch.save({'generator': state['generator'], 'critic': state['critic']}, p))
        checkpoint.save(state)
    candidate_target = max(1, len(support.real)//2)
    rng = np.random.default_rng(seed + 117)
    torch.manual_seed(seed + 309)
    index = rng.choice(len(support.real), size=candidate_target*12, p=support.probability)
    with torch.inference_mode():
        home, near, conds = support.pair_tensors(index, device)
        proposed = make_positive(generator, home, near, conds).cpu().numpy()*support.scale[index]+support.center[index]
    keep = support.filter(proposed, index)
    gap = np.abs(proposed @ weight + bias - support.cutoff[index])
    survivors = np.flatnonzero(keep)
    if len(survivors) > candidate_target:
        hard = 1. / (.25 + gap[survivors])
        survivors = rng.choice(survivors, candidate_target, replace=False, p=hard/hard.sum())
    generated = proposed[survivors].astype(np.float32)
    payment = support.pay[index[survivors]]

    def write(temp):
        with temp.open('wb') as stream:
            np.savez(stream, vectors=generated, payment=payment)

    atomic(result, write)
    save_json(folder / 'generation.json', {'anchors': len(support.real), 'proposed': len(proposed),
                                           'passed_support': int(keep.sum()), 'used': len(generated),
                                           'history': state['history']})
    return generated, payment


class ConservativeHead(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.register_buffer('weight', original.weight.detach().clone().reshape(-1))
        self.register_buffer('bias', original.bias.detach().clone().reshape(()))
        self.delta = nn.Sequential(nn.Linear(len(self.weight), 24), nn.LayerNorm(24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, vector):
        base = vector @ self.weight + self.bias
        correction = .8 * self.delta(vector).flatten().tanh()
        return base+correction, correction


def train_gan_head(network, data, folder, encoder, args, seed, device, train_probe=None):
    from .run import epoch_measurement

    digest = checksum(encoder / 'best.pt')
    save_json(folder / 'encoder.json', {'checkpoint_sha256': digest})
    bank_cache = folder / 'embeddings' / digest[:16]
    torch.manual_seed(seed + 216)
    head = ConservativeHead(network.model.classifier).to(device)
    best_file = folder / 'best.pt'
    memory = {}

    def predict(rows):
        key = (int(rows[0]), int(rows[-1]), len(rows))
        if key not in memory:
            memory[key] = cached_embeddings(network, data, rows, bank_cache)
        head.eval()
        with torch.inference_mode():
            return np.concatenate([head(torch.as_tensor(piece, device=device))[0].cpu().numpy()
                                   for piece in np.array_split(memory[key], len(rows)//8192 + 1)])

    if best_file.is_file() and (folder / 'training.json').is_file():
        if read_json(folder / 'training.json')['best_epoch'] == 0:
            return network.predict
        head.load_state_dict(torch.load(best_file, map_location='cpu', weights_only=True))
        return predict

    start = time.monotonic()
    train_rows = embedding_training_rows(data, args.head_negatives, seed)
    embedding = cached_embeddings(network, data, train_rows, bank_cache)
    weight, bias = head.weight.cpu().numpy(), float(head.bias)
    support = PositiveSupport(data, train_rows, embedding, weight, bias)
    synthesized, generated_payment = generate(support, weight, bias, folder, args.gan_epochs, seed, device,
                                              save_epochs=train_probe is not None)
    if not len(synthesized):
        # Keep the baseline scores if the distance test rejects every generated example.
        atomic(best_file, lambda p: torch.save(head.state_dict(), p))
        save_json(folder / 'training.json', {'best_epoch': 0, 'used_synthetic': 0,
                                              'history': [{'epoch': 0, **epoch_measurement(data, predict, args.k, train_probe)}],
                                              'reason': 'all candidates failed the training-only support check'})
        return network.predict
    labels = data.a['y'][train_rows]
    pos, neg = np.flatnonzero(labels), np.flatnonzero(labels == 0)
    normal_payment = data.a['category'][train_rows[neg], -1]
    normal_scores = embedding[neg] @ weight + bias
    hard_normal = {}
    for code in np.unique(generated_payment):
        eligible = np.flatnonzero(normal_payment == code)
        high = np.quantile(normal_scores[eligible], .9)
        hard_normal[code] = neg[eligible[normal_scores[eligible] >= high]]
    pos_weights = data.a['weight'][train_rows[pos]].astype(np.float64)
    pos_weights /= pos_weights.sum()
    optim = torch.optim.AdamW(head.delta.parameters(), lr=.001, weight_decay=1e-3)
    progress = torch_progress(folder / 'head_checkpoint')
    state = progress.restore()
    if state is None:
        baseline = {'epoch': 0, **epoch_measurement(data, predict, args.k, train_probe)}
        state = {'epoch': 0, 'step': 0, 'key': baseline['validation'], 'best_epoch': 0,
                 'best': {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}, 'history': [baseline]}
        if train_probe is not None:
            atomic(folder / 'models_by_epoch' / 'epoch_000.pt', lambda p: torch.save(state['best'], p))
    else:
        head.load_state_dict(state['head'])
        optim.load_state_dict(state['opt'])

    def save():
        progress.save({**state, 'head': head.state_dict(), 'opt': optim.state_dict()})

    for epoch in range(state['epoch'], args.head_epochs):
        if train_probe is not None and epoch - state['best_epoch'] >= args.patience:
            break
        head.train()
        for step in range(state['step'], args.head_steps):
            rng = np.random.default_rng([seed, epoch, step])
            true_pos = rng.choice(pos, 16, p=pos_weights)
            chosen = rng.integers(len(synthesized), size=8)
            rivals = np.concatenate([rng.choice(hard_normal[code], 16) for code in generated_payment[chosen]])
            true_neg = np.r_[rng.choice(neg, 128), rivals]
            base, correction = head(torch.as_tensor(embedding[np.r_[true_neg, true_pos]], device=device))
            fake_score, _ = head(torch.as_tensor(synthesized[chosen], device=device))
            targets = torch.cat((torch.zeros(256, device=device), torch.ones(16, device=device)))
            real_loss = F.binary_cross_entropy_with_logits(base, targets)
            rank_loss = F.softplus(base[128:256].reshape(8, 16) - fake_score[:, None] + .15).mean()
            loss = real_loss + .15*rank_loss + .25*correction.square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite score correction loss.')
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            state['step'] = step+1
            if state['step'] % 25 == 0:
                save()
        row = {'epoch': epoch+1, **epoch_measurement(data, predict, args.k, train_probe)}
        key = row['validation']
        if key > state['key']:
            state.update(key=key, best_epoch=epoch+1,
                         best={k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
        if train_probe is not None:
            atomic(folder / 'models_by_epoch' / f'epoch_{epoch+1:03d}.pt', lambda p: torch.save(head.state_dict(), p))
        state['history'].append(row)
        state.update(epoch=epoch+1, step=0)
        save()
    atomic(best_file, lambda p: torch.save(state['best'], p))
    save_json(folder / 'training.json', {'seconds': time.monotonic()-start, 'used_synthetic': len(synthesized),
                                         **{k: state[k] for k in ('best_epoch', 'key', 'history')}})
    head.load_state_dict(state['best'])
    return predict if state['best_epoch'] else network.predict
