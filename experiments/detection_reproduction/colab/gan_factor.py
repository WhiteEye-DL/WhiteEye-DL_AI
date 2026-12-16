"""보정층 원인 분리: 저장된 GINe 표현과 생성 사례를 그대로 쓰고 보정층 학습 조건을 하나씩만 바꾼다. CPU로 돈다.

(실행 전에 정한 설계. 12/15 00:40) 시드 42·43·44, 조건마다 생성 사례 있음/없음을 짝으로 둔다.
  base   : 원래 설정. 저장된 원래 학습 기록과 같은 값이 나와야 뒤의 조건을 믿는다
  w      : 실제 거래 BCE의 양성에 GINe와 같은 가중치(약 35.8배)
  pos64  : 한 묶음의 실제 양성 16건 -> 64건
  easy   : 어려운 정상(상위 10%) 대신 같은 결제수단 정상에서 무작위로 뽑음(BCE와 순위 손실 모두)
  w_easy : w와 easy를 함께. GINe가 배운 조건에 가장 가깝다
초기값, 학습률, 에폭당 96번, 최대 20에폭, patience 5는 그대로다. 9/7~8만 쓰고, 이 결과로 12개 모델을 바꾸지 않는다(탐색).
순위 기록: AP는 순위로만 정해지므로 보정 전후에 상위 K건에 새로 들어오거나 빠진 양성, 양성과 상위 정상의 순위 이동을 센다.
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
parser = argparse.ArgumentParser(description=__doc__)
for name in ("study", "cache", "run", "out"):
    parser.add_argument("--" + name, type=Path, required=True)
parser.add_argument("--seed44-run", type=Path, help="별도로 보관한 시드 44 결과 폴더")
options = parser.parse_args()
sys.path.insert(0, str(options.study.resolve()))
import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score as ap
from experiments.bank_detection.storage import read_json, save_json
from whiteeye_all_bank import augment as A, data as D, run as R
torch.set_num_threads(2)
RUN, OUT = options.run, options.out
data = D.BankViews(options.cache)
args = SimpleNamespace(**read_json(RUN / 'config.json'))
t = data.manifest['audit']
W = float(min(64., np.sqrt((t['train_unique'] - t['train_positive_unique']) / t['train_positive_unique'])))
VAL = {b: s['dev'] for b, s in data.targets.items()}
ARMS = {'base': {}, 'w': {'w': W}, 'pos64': {'npos': 64}, 'easy': {'hard': False}, 'w_easy': {'w': W, 'hard': False}}
q = lambda v: [round(float(x), 3) for x in np.quantile(v, [.05, .5, .95])]  # noqa: E731


def order(y, s, k):
    """보정 전(s)과 후(s+k)의 순위 비교. 순위는 1이 가장 높다."""
    a, b, n = rankdata(-s), rankdata(-(s + k)), int(y.sum())
    top = ~y & (a <= 10 * n)
    r = {'AP 전': round(float(ap(y, s)), 5), 'AP 후': round(float(ap(y, s + k)), 5), '양성 수': n, '보정 양성': q(k[y]), '보정 정상': q(k[~y]), '보정 상위 정상': q(k[top]),
         '한도(0.75 초과) 비율 양성·정상·상위정상': [round(float((np.abs(k[m]) > .75).mean()), 3) for m in (y, ~y, top)],
         '양성 순위 이동 중앙값(+면 내려감)': float(np.median((b - a)[y])), '상위 정상 순위 이동 중앙값': float(np.median((b - a)[top]))}
    for K in (n, 100, 500):
        i, j = y & (a <= K), y & (b <= K)
        r[f'상위 {K}건 양성: 전, 후, 새로 들어옴, 빠짐'] = [int(i.sum()), int(j.sum()), int((j & ~i).sum()), int((i & ~j).sum())]
    return r


result = {}
for seed in (42, 43, 44):
    base = options.seed44_run if seed == 44 and options.seed44_run is not None else RUN / f'seed_{seed}'
    gan = base / 'gine_gan'
    net = R.GNN(data, 'gine', args, seed, torch.device('cpu'))
    net.model.load_state_dict(torch.load(base / 'gine/best.pt', map_location='cpu', weights_only=True))
    store = next((gan / 'embeddings').iterdir())
    rows = A.embedding_training_rows(data, args.head_negatives, seed)
    X = A.cached_embeddings(net, data, rows, store)
    V = {b: A.cached_embeddings(net, data, v, store) for b, v in VAL.items()}
    Y = {b: data.a['y'][v].astype(bool) for b, v in VAL.items()}
    with np.load(gan / 'generated.npz') as z:
        made, pay = z['vectors'], z['payment']
    y = data.a['y'][rows]
    pos, neg = np.flatnonzero(y), np.flatnonzero(y == 0)
    npay = data.a['category'][rows[neg], -1]
    pw = data.a['weight'][rows[pos]].astype(np.float64)
    pw /= pw.sum()
    recorded = [h['validation'][0] for h in read_json(gan / 'training.json')['history']]
    for arm, c in ARMS.items():
        for fake in (True, False):
            # 원래 코드와 같은 순서로 초기화한다(생성 단계가 중간에 난수를 쓰지만 head는 그 앞에서 만들어진다)
            torch.manual_seed(seed + 216)
            head = A.ConservativeHead(net.model.classifier)
            w0, b0 = head.weight.numpy(), float(head.bias)
            ns = X[neg] @ w0 + b0
            pool = {}
            for code in np.unique(pay):
                e = np.flatnonzero(npay == code)
                pool[code] = neg[e[ns[e] >= np.quantile(ns[e], .9)]] if c.get('hard', True) else neg[e]
            opt = torch.optim.AdamW(head.delta.parameters(), lr=.001, weight_decay=1e-3)
            P = c.get('npos', 16)

            def look():
                head.eval()
                with torch.no_grad():
                    o = {b: [t.numpy() for t in head(torch.as_tensor(V[b]))] for b in V}
                return float(np.mean([ap(Y[b], o[b][0]) for b in V])), {b: o[b][1] for b in V}

            hist, best, last = [look()[0]], 0, None
            for epoch in range(args.head_epochs):
                if epoch - best >= args.patience:
                    break
                head.train()
                for step in range(args.head_steps):
                    rng = np.random.default_rng([seed, epoch, step])
                    tp = rng.choice(pos, P, p=pw)
                    ch = rng.integers(len(made), size=8)
                    rivals = np.concatenate([rng.choice(pool[code], 16) for code in pay[ch]])
                    tn = np.r_[rng.choice(neg, 128), rivals]
                    s, k = head(torch.as_tensor(X[np.r_[tn, tp]]))
                    target = torch.cat((torch.zeros(256), torch.ones(P)))
                    loss = F.binary_cross_entropy_with_logits(s, target, pos_weight=torch.tensor(c.get('w', 1.)))
                    if 'w' in c:      # 손실 크기가 커져 생성 사례의 비중이 달라지지 않게 가중 평균으로 나눈다
                        loss = loss * len(target) / (256 + P * c['w'])
                    if fake:
                        f = head(torch.as_tensor(made[ch]))[0]
                        loss = loss + .15 * F.softplus(s[128:256].reshape(8, 16) - f[:, None] + .15).mean()
                    loss = loss + .25 * k.square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                v, last = look()
                hist.append(v)
                if v > hist[best]:
                    best = epoch + 1
            with torch.no_grad():
                tr, g = head(torch.as_tensor(X))[1].numpy(), head(torch.as_tensor(made))[1].numpy()
            r = {'선택 에폭': best, '검증 AP': [round(x, 5) for x in hist], '마지막 에폭 순위': {b: order(Y[b], V[b] @ w0 + b0, last[b]) for b in V},
                 '마지막 에폭 보정(5,50,95%) 학습 양성·학습 정상·생성': [q(tr[y == 1]), q(tr[y == 0]), q(g)]}
            if arm == 'base' and fake:
                r['원래 기록과 최대 차이'] = float(np.abs(np.array(hist[:len(recorded)]) - recorded[:len(hist)]).max())
            result[f'{seed} {arm} {"생성" if fake else "생성 없음"}'] = r
            print(seed, arm, '생성' if fake else '생성 없음', '선택', best, r['검증 AP'], r.get('원래 기록과 최대 차이', ''), flush=True)
    save_json(OUT / 'gan_factor.json', result)
print('FACTOR_OK', flush=True)
