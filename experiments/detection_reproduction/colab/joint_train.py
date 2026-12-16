"""GINe와 GAN을 처음부터 함께 학습하는 추가 실험(전종문 12/14 23:21 요청). 기존 GINe+GAN 결과와는 폴더도 설정도 따로 둔다.

  joint_gan  : GINe 부호기, 분류층, 보정층, 생성기, 판별기를 모두 새로 초기화해 같은 단계에서 함께 학습
  joint_head : 생성 사례(생성기, 판별기, 순위 손실)만 뺀 같은 구조. 배치, 시드, 에폭 수가 같다. GAN 효과는 이 둘을 비교한다
  joint_gine : 보정층도 뺀 GINe 단독. 에폭 상한과 조기 종료를 위 두 조건과 같게 둔 기준
  joint_copy : 생성기 대신 같은 방식으로 뽑은 실제 양성 표현을 그대로 복제해 순위 손실에 넣음. 생성의 효과는 joint_gan과 이것을 비교한다
함께 학습하는 방식
  1) 매 단계: 실제 거래 배치로 원래 GINe와 같은 가중 손실(+보정 크기 0.25배)
  2) joint_gan은 같은 단계에서 판별기와 생성기를 한 번씩 갱신하고, 거리 검사를 통과한 생성 사례가
     이번 배치의 어려운 정상보다 위에 오도록 순위 손실 0.15배를 더한다. 이 손실은 GINe 부호기까지 전달된다
     (갱신은 하나의 total 손실로 GINe 부호기, 분류층, 보정층을 함께, 생성기와 판별기는 각자의 손실로 한다.
      생성 사례의 표현 자체는 detach하므로 탐지 손실이 생성기로 가지는 않는다. 부호기에는 비교 대상인 정상 거래 쪽으로 전달된다)
  3) 생성의 근거가 되는 양성 표현은 GINe가 바뀌므로 REFRESH 단계마다 학습 기간 거래로 다시 계산한다
학습 9/1~6, 에폭 선택 9/7~8(001, 012, 070 평균 AP). 9/9 이후는 읽지 않는다.
실행마다 run_<ID> 폴더를 따로 쓰고 OWNER.json으로 중복 실행을 막는다(run_lock.py).
사용: python joint_train.py --arm joint_gan --seed 42 --cache work/data/ID --run runs/ID --out joint
"""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

p = argparse.ArgumentParser()
p.add_argument('--arm', choices=('joint_gan', 'joint_head', 'joint_gine', 'joint_copy'), required=True)
p.add_argument('--seed', type=int, required=True)
for n in ('cache', 'run', 'out'):
    p.add_argument('--' + n, type=Path, required=True)
p.add_argument('--epochs', type=int, default=40)
p.add_argument('--patience', type=int, default=10)
p.add_argument('--refresh', type=int, default=1000)
p.add_argument('--max-steps', type=int, default=0, help='시험용: 에폭마다 이만큼만')
p.add_argument('--check', type=int, default=0, help='이만큼만 갱신하며 기울기 전달과 생성 근거 갱신을 확인하고 끝냄')
a = p.parse_args()
sys.argv = sys.argv[:1]
sys.path[:0] = [str(Path.cwd()), str(Path(__file__).parent)]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402
import fast_run as fast  # noqa: E402
import run_lock  # noqa: E402
from experiments.bank_detection.storage import atomic, checksum, read_json, save_json, torch_progress  # noqa: E402
from whiteeye_all_bank import augment as A, data as D, run as R  # noqa: E402
from whiteeye_all_bank.epoch_report import train_ap_probe, write_epoch_report  # noqa: E402

REFRESH, NORMALS = a.refresh, 20000
torch.set_num_threads(min(4, torch.get_num_threads()))
device = torch.device('cuda')
data = D.BankViews(a.cache)
fast.check(data, 512, [12, 6], 4)
D.BankViews.batch_graph, D.BankViews.tabular = fast.fast_graph, fast.fast_tabular
args = SimpleNamespace(**read_json(a.run / 'config.json'))
probe, meta = train_ap_probe(data, args.train_ap_size)
folder, guard = run_lock.claim(a.out / f'seed_{a.seed}' / a.arm, 0 if a.check or a.max_steps else run_lock.SETTLE)
save_json(folder / 'config.json', {
    'run_id': guard.run_id, 'arm': a.arm, 'seed': a.seed, 'epochs': a.epochs, 'patience': a.patience, 'refresh': REFRESH, 'normals': NORMALS,
    'max_steps': a.max_steps, 'data_id': a.cache.name, 'base_config': vars(args), 'code': checksum(Path(__file__))})


class Joint(R.GNN):
    """GINe와 보정층을 한 모델로 둔다. 점수 = GINe 점수 + 0.8·tanh(보정층)."""

    def __init__(self):
        super().__init__(data, 'gine', args, a.seed, device)
        torch.manual_seed(a.seed + 216)
        self.model.delta = nn.Sequential(nn.Linear(32, 24), nn.LayerNorm(24), nn.SiLU(), nn.Linear(24, 1)).to(device)
        nn.init.zeros_(self.model.delta[-1].weight)
        nn.init.zeros_(self.model.delta[-1].bias)

    def score(self, z):
        base = self.model.classifier(self.model.dropout(z)).squeeze(1)
        correction = torch.zeros_like(base) if a.arm == 'joint_gine' else .8 * self.model.delta(z).flatten().tanh()
        return base + correction, correction

    def forward(self, rows, day, embedding=False):
        z = super().forward(rows, day, embedding=True)
        return z if embedding else self.score(z)[0]


net = Joint()
main = torch.optim.AdamW(net.model.parameters(), lr=.0008, weight_decay=1e-4)
cond = data.category_sizes[-1]
torch.manual_seed(a.seed + 17)
gen = nn.Sequential(nn.Linear(32 + cond + 16, 64), nn.LeakyReLU(.2), nn.Linear(64, 4)).to(device)
critic = nn.Sequential(nn.Linear(64 + cond, 64), nn.LeakyReLU(.2), nn.Linear(64, 1)).to(device)
g_opt, c_opt = (torch.optim.Adam(m.parameters(), lr=3e-4, betas=(.5, .9)) for m in (gen, critic))
parts = {'model': net.model, 'main': main, 'gen': gen, 'critic': critic, 'g_opt': g_opt, 'c_opt': c_opt}
support_rows = A.embedding_training_rows(data, NORMALS, a.seed)
assert int(data.a['day'][support_rows].max()) <= 5      # 생성 근거는 학습 9/1~6 거래뿐
use_gan, use_fake = a.arm == 'joint_gan', a.arm in ('joint_gan', 'joint_copy')


def refresh():
    """지금의 GINe로 학습 양성과 정상 표본의 표현을 다시 계산해 생성 근거를 만든다."""
    z = net.predict(support_rows, embedding=True)
    net.model.train()
    c = net.model.classifier
    support = A.PositiveSupport(data, support_rows, z, c.weight.detach().cpu().numpy().reshape(-1), float(c.bias.detach()))
    support.check = Filter(support)
    return support


class Filter:
    """support.filter와 같은 거리 판정을 GPU로 한다(원래는 sklearn이라 단계마다 CPU를 기다린다).
    생성 근거를 새로 만들 때마다 첫 20단계는 원래 함수와 대조하고, 하나라도 다르면 원래 함수를 쓴다."""

    def __init__(self, support):
        self.s, self.left, self.same = support, 20, True
        self.g = {c: [torch.as_tensor(np.asarray(t._fit_X), device=device, dtype=torch.float32) for t in g[3:]] for c, g in support.groups.items()}

    def fast(self, raw, idx):
        keep = np.zeros(len(idx), dtype=bool)
        for code in np.unique(self.s.pay[idx]):
            at = np.flatnonzero(self.s.pay[idx] == code)
            center, scale, radius = self.s.groups[int(code)][:3]
            x = (raw[torch.as_tensor(at, device=device)] - torch.as_tensor(center, device=device)) / torch.as_tensor(scale, device=device)
            dp, dn = (torch.cdist(x.float(), t, compute_mode='donot_use_mm_for_euclid_dist').min(1).values for t in self.g[int(code)])
            keep[at] = ((dp <= radius) & (dp <= dn) & (dp > 1e-6)).cpu().numpy()
        return keep

    def __call__(self, raw, idx):
        if self.same and not self.left:
            return self.fast(raw, idx)
        true = self.s.filter(raw.cpu().numpy(), idx)
        if self.same:
            self.left -= 1
            self.same = np.array_equal(true, self.fast(raw, idx))
            if not self.same:
                print('거리 판정이 달라 원래 함수를 씀', flush=True)
        return true


def gan_step(support, rng, log):
    """augment.generate의 한 단계와 같은 손실로 판별기와 생성기를 갱신하고, 검사를 통과한 생성 사례를 돌려준다."""
    idx = rng.choice(len(support.real), size=96, p=support.probability)
    if not use_gan:       # joint_copy: 같은 확률로 뽑은 실제 양성을 그대로 쓴다
        idx = idx[:8]
        return torch.as_tensor(support.real[idx], device=device), support.pay[idx]
    home, near, conds = support.pair_tensors(idx, device)
    context = torch.cat((home, conds), dim=1)
    real = near[torch.arange(len(home), device=device), torch.randint(4, (len(home),), device=device)]
    fake = A.make_positive(gen, home, near, conds)
    mix = torch.rand((len(real), 1), device=device)
    middle = (mix * real + (1 - mix) * fake.detach()).requires_grad_(True)
    grad, = torch.autograd.grad(critic(torch.cat((middle, context), dim=1)).sum(), middle, create_graph=True)
    c_loss = (critic(torch.cat((fake.detach(), context), dim=1)).mean() - critic(torch.cat((real, context), dim=1)).mean()
              + 10 * (grad.norm(dim=1) - 1).square().mean())
    c_opt.zero_grad(set_to_none=True)
    c_loss.backward()
    c_opt.step()
    critic.requires_grad_(False)
    raw = fake * torch.as_tensor(support.scale[idx], device=device) + torch.as_tensor(support.center[idx], device=device)
    c = net.model.classifier
    logit = raw @ c.weight.detach().reshape(-1) + c.bias.detach()
    g_loss = (-critic(torch.cat((fake, context), dim=1)).mean()
              + .35 * F.smooth_l1_loss(logit, torch.as_tensor(support.cutoff[idx], device=device) - .20))
    g_opt.zero_grad(set_to_none=True)
    g_loss.backward()
    g_opt.step()
    critic.requires_grad_(True)
    raw = raw.detach()
    ok = np.flatnonzero(support.check(raw, idx))
    log['passed'] += len(ok)
    log['proposed'] += len(idx)
    log['g_loss'] += float(g_loss.detach())
    log['c_loss'] += float(c_loss.detach())
    ok = ok[:8]
    return raw[torch.as_tensor(ok, device=device)], support.pay[idx[ok]]


def rank_loss(z, score, rows, y, fake, pay):
    """생성 사례마다 이번 배치에서 같은 결제수단의 점수가 높은 정상 16건(모자라면 있는 만큼)과 비교한다."""
    payment, terms = data.a['category'][rows, -1], []
    fake_score = net.score(fake)[0]
    for code in np.unique(pay):
        pool = torch.as_tensor(np.flatnonzero((payment == code) & (y == 0)), device=device)
        if not len(pool):
            continue
        rivals = score[pool].topk(min(16, len(pool))).values
        mine = fake_score[torch.as_tensor(np.flatnonzero(pay == code), device=device)]
        terms.append(F.softplus(rivals[None, :] - mine[:, None] + .15).mean(1))
    return torch.cat(terms).mean() if terms else score.sum() * 0


progress = torch_progress(folder / 'checkpoint')
state = progress.restore()
if state is None:
    state = {'epoch': 0, 'step': 0, 'best_epoch': 0, 'key': [-1., -1.], 'history': [], 'seconds': 0., 'log': {}}
else:
    for name, part in parts.items():
        part.load_state_dict(state[name])
    print(f'{a.arm} 이어서 {state["epoch"] + 1}에폭 {state["step"]}단계부터', flush=True)
start = time.monotonic()


def norms(loss):
    """손실 하나가 각 부분에 보내는 기울기 크기(전달되지 않으면 None)."""
    names, ps = zip(*net.model.named_parameters())
    out = {}
    for n, g in zip(names, torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)):
        k = '.'.join(n.split('.')[:2]) if n.startswith(('convs', 'layers')) else n.split('.')[0]
        if g is not None:
            out[k] = out.get(k, 0.) + float(g.square().sum())
        else:
            out.setdefault(k, None) if k not in out else None
    return {k: None if v is None else round(v ** .5, 6) for k, v in out.items()}


def save():
    """REFRESH 경계에서만 저장한다. 다시 켜면 같은 모델로 생성 근거를 다시 계산하므로 이어 한 결과가 같다."""
    global start
    guard.check()
    state['seconds'] += time.monotonic() - start
    progress.save({**state, **{k: v.state_dict() for k, v in parts.items()}})
    start = time.monotonic()


best = folder / 'best.pt'
if not (best.is_file() and (folder / 'training.json').is_file()):
    t = data.manifest['audit']
    positive_weight = min(64., np.sqrt((t['train_unique'] - t['train_positive_unique']) / t['train_positive_unique']))
    for epoch in range(state['epoch'], a.epochs):
        if epoch - state['best_epoch'] >= a.patience:
            break
        net.model.train()
        if not state['step']:
            state['log'] = dict.fromkeys(('steps', 'main', 'rank', 'correction', 'passed', 'proposed', 'g_loss', 'c_loss'), 0.)
        support, first = None, state['step']
        for step, (day, rows) in enumerate(net.batches(epoch)):
            if a.max_steps and step >= a.max_steps:
                break
            if step < state['step']:
                continue
            if step % REFRESH == 0 and step > first:
                save()
            if use_fake and (support is None or step % REFRESH == 0):
                before, support = support, refresh()
                if a.check and before is not None and before.real.shape == support.real.shape:
                    print('생성 근거 갱신: 양성 표현의 평균 이동', round(float(np.linalg.norm(support.real - before.real, axis=1).mean()), 4),
                          '표현 크기', round(float(np.linalg.norm(support.real, axis=1).mean()), 4), flush=True)
            torch.manual_seed(a.seed + 1_000_003 * epoch + step)
            y = data.a['y'][rows]
            labels = torch.as_tensor(y, device=device, dtype=torch.float32)
            weights = torch.as_tensor(data.a['weight'][rows], device=device)
            z = net.forward(rows, day, embedding=True)
            score, correction = net.score(z)
            loss = F.binary_cross_entropy_with_logits(score, labels, reduction='none')
            loss = (loss * weights * (1 + (positive_weight - 1) * labels)).sum() / weights.sum()
            penalty = correction.square().mean()
            log = state['log']
            log['steps'] += 1
            log['main'] += float(loss.detach())
            log['correction'] += float(correction.detach().abs().mean())
            total = loss + .25 * penalty
            if use_fake:
                fake, pay = gan_step(support, np.random.default_rng([a.seed, epoch, step, 237]), log)
                if len(fake):
                    extra = rank_loss(z, score, rows, y, fake, pay)
                    log['rank'] += float(extra.detach())
                    total = total + .15 * extra
            if a.check and step % 50 == 1:
                print(step, '분류 손실 기울기', norms(loss), '| 순위 손실 기울기', norms(extra) if use_fake and len(fake) else None, '| 생성기·판별기 기울기',
                      [round(sum(float(p.grad.square().sum()) for p in m.parameters() if p.grad is not None) ** .5, 5) for m in (gen, critic)], flush=True)
            if a.check and step >= a.check:
                print('거리 판정 대조', support.check.same if use_gan else None, '단계당', round((time.monotonic() - start) / step, 4), '초', flush=True)
                raise SystemExit('CHECK_OK')
            if not torch.isfinite(total):
                raise RuntimeError('유한하지 않은 손실')
            main.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.model.parameters(), max_norm=5.)
            main.step()
            state['step'] = step + 1
        log = state['log']
        n = max(1., log['steps'])
        row = {'epoch': epoch + 1, **R.epoch_measurement(data, net.predict, args.k, probe),
               'joint': {k: log[k] / n for k in ('main', 'rank', 'correction', 'g_loss', 'c_loss')}
               | {'pass_rate': log['passed'] / max(1., log['proposed']), 'steps': log['steps']}}
        key = row['validation']
        weights_now = {k: v.detach().cpu().clone() for k, v in net.model.state_dict().items()}
        if key > state['key']:
            state.update(key=key, best_epoch=epoch + 1, best=weights_now)
        atomic(folder / 'models_by_epoch' / f'epoch_{epoch + 1:03d}.pt', lambda f: torch.save(weights_now, f))
        state['history'].append(row)
        state.update(epoch=epoch + 1, step=0)
        save()
        print(f'{a.seed} {a.arm} epoch {epoch + 1}/{a.epochs} validation AP={key[0]:.6f} '
              + str({k: round(v, 4) for k, v in row['joint'].items()}), flush=True)
    atomic(best, lambda f: torch.save(state['best'], f))
    save_json(folder / 'training.json', {k: state[k] for k in ('seconds', 'best_epoch', 'history', 'key')})
net.model.load_state_dict(torch.load(best, map_location='cpu', weights_only=True))
write_epoch_report(folder, a.seed, 'gine', meta)
R.atomic(folder / 'results.csv', R.pl.DataFrame(R.record(data, net.predict, folder, args.k, a.seed, a.arm)).write_csv)
h = read_json(folder / 'training.json')
print(a.seed, a.arm, '최고', h['best_epoch'], [round(x['validation'][0], 5) for x in h['history']], flush=True)
guard.finish()
