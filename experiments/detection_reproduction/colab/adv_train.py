"""GINe+GAN Joint v2(내부 이름): GINe가 판별기를 겸하는 적대 학습과 대조군.
전종문 12/15 01:04 요청(원래 GAN의 취지대로, GAN+GNN 선행연구의 구현을 참고). 논문 세 편의 재현이 아니라 아래 부분만 참고해 새로 짠 것이다.

참고한 부분
  DR-GCN(Shi 외, IJCAI 2020)  : 판별 손실로 판별기와 그래프 합성곱 층을 함께 갱신. 생성기 1번 : 판별기 1번(M=1). 클래스를 맞춘 묶음
  ImGAGN(Qu 외, KDD 2021)     : GNN 하나가 진짜/가짜와 소수/다수를 함께 구분. 생성 사례를 소수 클래스로 학습
  GGA(Meng 외, CIKM 2023)     : 잡음에서 특징을 직접 생성. 사기 분류 손실을 생성기에도 전달. 소수 사례를 조금만 더함
자체적으로 바꾼 부분
  논문은 노드(와 간선)를 그래프에 넣지만 여기서는 거래의 32차원 표현을 만들고 간선은 만들지 않는다. 그래서 생성 사례의 분류 손실은
  분류층과 생성기까지만 가고 부호기는 진짜/가짜 손실의 실제 양성 쪽으로만 영향을 받는다. 조건은 결제수단이다.
  배치 512건에 같은 날짜의 실제 양성 32건을 덧붙인다. 진짜/가짜 손실의 무게 0.1, 생성 사례 전체의 무게 = 실제 양성 전체의 무게. DR-GCN의 분포 맞춤,
  ImGAGN의 거리 항, GGA의 간선 생성은 넣지 않았다

조건 네 개. 초기 가중치, 배치 순서, 덧붙인 양성 32건, dropout 난수, 학습률, 에폭 상한, 선택 규칙이 같다
  gine : 덧붙인 양성을 손실에 쓰지 않는다(GINe 단독)
  real : 덧붙인 실제 양성 32건을 양성으로 한 번 더 학습한다. 진짜/가짜 손실은 없다
  mix  : gan과 손실이 모두 같고, 생성 사례만 실제 양성 두 건의 표현을 무작위로 섞은 것으로 바꾼다(생성기 없음)
  gan  : 생성기가 잡음과 결제수단으로 만든 사례를 쓴다
읽는 법: gan - mix = 생성기의 효과, mix - real = 표현을 섞고 진짜/가짜 손실을 더한 효과(둘이 함께 바뀜), real - gine = 실제 양성을 더 보여 준 효과
학습 9/1~6, 에폭 선택 9/7~8(001, 012, 070 평균 AP). 9/9 이후는 읽지 않는다.
사용: python adv_train.py --arm gan --seed 42 --cache work/data/ID --run runs/ID --out joint_v2
"""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

p = argparse.ArgumentParser()
p.add_argument('--arm', choices=('gine', 'real', 'mix', 'gan'), required=True)
p.add_argument('--seed', type=int, required=True)
for n in ('cache', 'run', 'out'):
    p.add_argument('--' + n, type=Path, required=True)
p.add_argument('--epochs', type=int, default=40)
p.add_argument('--patience', type=int, default=10)
p.add_argument('--max-steps', type=int, default=0, help='시험용: 에폭마다 이만큼만')
p.add_argument('--save-every', type=int, default=1000)
p.add_argument('--stop-at', type=int, default=0, help='시험용: 이 단계에서 저장하고 끝냄(다시 켜면 이어짐)')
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
from whiteeye_all_bank import data as D, run as R  # noqa: E402
from whiteeye_all_bank.epoch_report import train_ap_probe, write_epoch_report  # noqa: E402

EXTRA, NOISE, ADV, PROBE = 32, 32, .1, 250
torch.set_num_threads(min(4, torch.get_num_threads()))
device = torch.device('cuda')
data = D.BankViews(a.cache)
fast.check(data, 512, [12, 6], 4)
D.BankViews.batch_graph, D.BankViews.tabular = fast.fast_graph, fast.fast_tabular
args = SimpleNamespace(**read_json(a.run / 'config.json'))
probe, meta = train_ap_probe(data, args.train_ap_size)
folder, guard = run_lock.claim(a.out / f'seed_{a.seed}' / a.arm, 0 if a.stop_at or a.max_steps else run_lock.SETTLE)
save_json(folder / 'config.json', {
    'run_id': guard.run_id, 'model': 'GINe+GAN Joint v2', 'arm': a.arm, 'seed': a.seed, 'epochs': a.epochs, 'patience': a.patience, 'extra': EXTRA, 'noise': NOISE, 'adv_weight': ADV,
    'max_steps': a.max_steps, 'data_id': a.cache.name, 'base_config': vars(args), 'code': checksum(Path(__file__))})


net = R.GNN(data, 'gine', args, a.seed, device)
cond = data.category_sizes[-1]
torch.manual_seed(a.seed + 17)
gen = nn.Sequential(nn.Linear(NOISE + cond, 64), nn.LeakyReLU(.2), nn.Linear(64, 64), nn.LeakyReLU(.2), nn.Linear(64, 32)).to(device)
real_head = nn.Sequential(nn.Linear(32 + cond, 64), nn.LeakyReLU(.2), nn.Linear(64, 1)).to(device)
main = torch.optim.AdamW([*net.model.parameters(), *real_head.parameters()], lr=.0008, weight_decay=1e-4)
g_opt = torch.optim.Adam(gen.parameters(), lr=3e-4, betas=(.5, .9))
parts = {'model': net.model, 'main': main, 'gen': gen, 'real_head': real_head, 'g_opt': g_opt}
positives = {day: rows[data.a['y'][rows] == 1] for day, rows in data.train_by_day.items()}
assert max(positives) <= 5 and min(map(len, positives.values())) >= EXTRA      # 학습 9/1~6 거래뿐, 날마다 32건 이상
adversarial = a.arm in ('gan', 'mix')
bce = F.binary_cross_entropy_with_logits


def classify(z):
    return net.model.classifier(net.model.dropout(z)).squeeze(1)


def frozen(modules, on):
    for m in modules:
        m.requires_grad_(not on)


progress = torch_progress(folder / 'checkpoint')
state = progress.restore()
if state is None:
    state = {'epoch': 0, 'step': 0, 'best_epoch': 0, 'key': [-1., -1.], 'history': [], 'seconds': 0., 'log': {}}
else:
    for name, part in parts.items():
        part.load_state_dict(state[name])
    print(f'{a.arm} 이어서 {state["epoch"] + 1}에폭 {state["step"]}단계부터', flush=True)
start = time.monotonic()


def copies(*modules):
    return [q.detach().clone() for m in modules for q in m.parameters()]


def moved(before, *modules):
    """파라미터가 조금이라도 바뀌었으면 그 크기."""
    return max(float((q.detach() - b).abs().max()) for b, q in zip(before, (q for m in modules for q in m.parameters())))


def norm(loss, params):
    """손실 하나가 params에 보내는 기울기 크기."""
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return sum(float(x.square().sum()) for x in g if x is not None) ** .5


def nearest(x, y, same=False):
    d = torch.cdist(x, y)
    return float((d + torch.eye(len(d), device=device) * 1e9 if same else d).min(1).values.mean())


def mixed(real, kind):
    """같은 결제수단의 다른 실제 양성과 무작위 비율로 섞는다(짝이 없으면 그대로)."""
    pair = (kind @ kind.T) * (1 - torch.eye(EXTRA, device=device)) * (torch.rand(EXTRA, EXTRA, device=device) + 1e-3) + 1e-6 * torch.eye(EXTRA, device=device)
    t = torch.rand(EXTRA, 1, device=device)
    return t * real + (1 - t) * real[pair.argmax(1)]


def save():
    global start
    guard.check()
    flush()
    state['seconds'] += time.monotonic() - start
    progress.save({**state, **{k: v.state_dict() for k, v in parts.items()}})
    start = time.monotonic()


LOG = ('main', 'extra', 'adv', 'g_real', 'g_class', 'seen_real', 'seen_fake', 'fake_as_positive', 'spread', 'steps')      # 단계마다
encoder = [q for n, q in net.model.named_parameters() if not n.startswith('classifier')]
head = list(net.model.classifier.parameters())
groups = {'encoder': encoder, 'classifier': head, 'real_head': list(real_head.parameters()), 'generator': list(gen.parameters())}
sums = torch.zeros(len(LOG), device=device)       # GPU에 쌓아 두고 저장할 때만 옮긴다(단계마다 기다리지 않게)


def flush():
    values = sums.tolist()
    if not np.isfinite(values).all():
        raise RuntimeError('유한하지 않은 손실')
    for k, v in zip(LOG, values):
        state['log'][k] = state['log'].get(k, 0.) + v
    sums.zero_()


def note(**values):
    """PROBE 단계마다 재는 값."""
    for k, v in values.items():
        total, n = state['log'].get('~' + k, [0., 0])
        state['log']['~' + k] = [total + v, n + 1]


def size(params):
    return float(torch.cat([q.detach().flatten() for q in params]).norm())


measured, original_metrics = [], R.metrics


def keep_metrics(*q):
    measured.append(original_metrics(*q))
    return measured[-1]


R.metrics = keep_metrics
best = folder / 'best.pt'
if not (best.is_file() and (folder / 'training.json').is_file()):
    t = data.manifest['audit']
    rate = t['train_positive_unique'] / t['train_unique']
    positive_weight = min(64., np.sqrt((t['train_unique'] - t['train_positive_unique']) / t['train_positive_unique']))
    for epoch in range(state['epoch'], a.epochs):
        if epoch - state['best_epoch'] >= a.patience:
            break
        net.model.train()
        if not state['step']:
            state['log'] = {}
            state['anchor'] = {k: [q.detach().cpu().clone() for q in v] for k, v in groups.items()}
        first, days = state['step'], []
        for step, (day, rows) in enumerate(net.batches(epoch)):
            if a.max_steps and step >= a.max_steps:
                break
            if int(day) not in days:
                days.append(int(day))
            if step < state['step']:
                continue
            if step % a.save_every == 0 and step > first:
                save()
                if a.stop_at and step >= a.stop_at:
                    raise SystemExit('STOPPED')
            extra = np.random.default_rng([a.seed, epoch, step, 237]).choice(positives[day], EXTRA, replace=False)
            torch.manual_seed(a.seed + 1_000_003 * epoch + step)
            labels = torch.as_tensor(data.a['y'][rows], device=device, dtype=torch.float32)
            weights = torch.as_tensor(data.a['weight'][rows], device=device)
            z = net.forward(np.concatenate((rows, extra)), day, embedding=True)
            z, real = z[:len(rows)], z[len(rows):]
            loss = bce(classify(z), labels, reduction='none')
            loss = (loss * weights * (1 + (positive_weight - 1) * labels)).sum() / weights.sum()
            probing = step % PROBE == PROBE - 1
            one, zero = torch.ones(EXTRA, device=device), torch.zeros(EXTRA, device=device)
            adv = more = g_real = g_class = none = loss.detach() * 0
            stats = [none] * 4
            if a.arm == 'real':
                more = bce(classify(real), one)
            if adversarial:
                kind = F.one_hot(torch.as_tensor(data.a['category'][extra, -1].astype(np.int64), device=device), cond).float()
            if a.arm == 'gan':
                # 생성기만 갱신한다. 두 층은 얼리고, 부호기는 이 계산에 나오지 않는다
                fake = gen(torch.cat((torch.randn(EXTRA, NOISE, device=device), kind), dim=1))
                before = copies(net.model, real_head) if probing else None
                frozen((real_head, net.model.classifier), True)
                g_real = bce(real_head(torch.cat((fake, kind), dim=1)).squeeze(1), one)
                g_class = bce(net.model.classifier(fake).squeeze(1), one)
                if probing:
                    note(grad_generator_from_real=norm(g_real, groups['generator']), grad_generator_from_class=norm(g_class, groups['generator']))
                g_opt.zero_grad(set_to_none=True)
                (g_real + g_class).backward()
                g_opt.step()
                frozen((real_head, net.model.classifier), False)
                if probing and moved(before, net.model, real_head):
                    raise RuntimeError('생성기 갱신에서 GINe나 진짜/가짜 층이 바뀜')
            if a.arm == 'mix':
                fake = mixed(real.detach(), kind)
            if adversarial:
                fake = fake.detach()
                on_real = real_head(torch.cat((real, kind), dim=1)).squeeze(1)
                on_fake = real_head(torch.cat((fake, kind), dim=1)).squeeze(1)
                adv = (bce(on_real, one) + bce(on_fake, zero)) / 2
                seen = net.model.classifier(net.model.dropout(fake)).squeeze(1)
                more = bce(seen, one)
                stats = [(on_real > 0).float().mean(), (on_fake < 0).float().mean(), (seen > 0).float().mean(), fake.std(0).mean() / real.detach().std(0).mean()]
            total = loss + positive_weight * rate * more + ADV * adv
            sums += torch.stack([q.detach().float() for q in (loss, more, adv, g_real, g_class, *stats)] + [torch.ones((), device=device)])
            if probing:
                note(grad_encoder_from_main=norm(loss, encoder), grad_classifier_from_main=norm(loss, head))
                if a.arm != 'gine':
                    note(grad_encoder_from_extra=norm(more, encoder), grad_classifier_from_extra=norm(more, head))
                if adversarial:
                    held = real.detach()
                    note(grad_encoder_from_adv=norm(adv, encoder), grad_real_head_from_adv=norm(adv, groups['real_head']),
                         near_fake_real=nearest(fake, held), near_real_real=nearest(held, held, True), near_fake_fake=nearest(fake, fake, True),
                         center_gap=float((fake.mean(0) - held.mean(0)).norm()), real_size=float(held.norm(dim=1).mean()))
                before = copies(gen)
            main.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_([*net.model.parameters(), *real_head.parameters()], max_norm=5.)
            main.step()
            if probing and moved(before, gen):
                raise RuntimeError('GINe 갱신에서 생성기가 바뀜')
            state['step'] = step + 1
        flush()
        log, n = state['log'], max(1., state['log'].get('steps', 0.))
        measured.clear()
        row = {'epoch': epoch + 1, **R.epoch_measurement(data, net.predict, args.k, probe)}
        row['banks'] = {bank: {k: m[k] for k in ('AP', 'F1', 'found')} for bank, m in zip(data.targets, measured)}
        row['days'] = [f'9/{d + 1}' for d in days]
        row['last_day'] = row['days'][-1]
        row['adversarial'] = {k: log[k] / n for k in LOG[:-1]} | {k[1:]: v[0] / v[1] for k, v in log.items() if k[0] == '~'}
        row['counts'] = {'steps': int(n), 'made': int(n) * EXTRA if adversarial else 0, 'excluded': 0}      # 거르는 단계가 없어 제외는 늘 0건
        row['moved'] = {k: float(torch.cat([(q.detach().cpu() - b).flatten() for q, b in zip(v, state['anchor'][k])]).norm()) / size(v) for k, v in groups.items()}
        key = row['validation']
        weights_now = {k: v.detach().cpu().clone() for k, v in net.model.state_dict().items()}
        if key > state['key']:
            state.update(key=key, best_epoch=epoch + 1, best=weights_now)
        atomic(folder / 'models_by_epoch' / f'epoch_{epoch + 1:03d}.pt', lambda f: torch.save(weights_now, f))
        state['history'].append(row)
        state.update(epoch=epoch + 1, step=0)
        save()
        print(f'{a.seed} {a.arm} epoch {epoch + 1}/{a.epochs} validation AP={key[0]:.6f} last={row["last_day"]} '
              + str({k: round(v, 4) for k, v in (row['adversarial'] | row['moved']).items()}), flush=True)
    atomic(best, lambda f: torch.save(state['best'], f))
    save_json(folder / 'training.json', {k: state[k] for k in ('seconds', 'best_epoch', 'history', 'key')})
net.model.load_state_dict(torch.load(best, map_location='cpu', weights_only=True))
write_epoch_report(folder, a.seed, 'gine', meta)
R.atomic(folder / 'results.csv', R.pl.DataFrame(R.record(data, net.predict, folder, args.k, a.seed, a.arm)).write_csv)
h = read_json(folder / 'training.json')
print(a.seed, a.arm, '최고', h['best_epoch'], [round(x['validation'][0], 5) for x in h['history']], flush=True)
guard.finish()
