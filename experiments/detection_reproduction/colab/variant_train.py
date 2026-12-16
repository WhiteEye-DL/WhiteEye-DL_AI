"""IBM 최신 논문의 기법을 전종문의 GINe에 하나씩 넣어 보는 별도 실험(전종문 12/15 01:36, 02:29 요청).

--variant
  multi : 같은 두 계좌 사이의 거래를 먼저 묶고 이웃끼리 모음. 참고 MEGA-GNN(arXiv 2412.00241 v3) 3.3절 식 1, 4~7
          h_ij = MLP([평균, 최소, 최대, 표준편차, log(1+건수)]). log(1+건수)는 우리가 넣음
  temp  : 최근 거래에 더 큰 가중치. 참고 TeMP-TraG(arXiv 2503.16901) 4.3절 식 10, 11(거래를 묶지 않는 판)
          가중치 = 1 + softmax(시각). 논문에 시각의 단위가 없어 하루를 1로 둠(하루 차이면 가중치 비율 e배)
  salt  : 이웃 통계와 어텐션을 층마다 합침. 참고 SALT-GNN(arXiv 2607.10131) 3절 식 2~11, 어텐션은 SALT-GAT처럼 덧셈형(머리 4개)
          통계는 평균, 표준편차, 최소, 최대 x 거래 수 보정 세 가지. 마지막 (이전 + 새 값)/2는 우리 부호기에 이미 있어 그대로 씀
  gat   : 부호기를 전종문의 GAT로 바꿈. --arm gan과 함께 쓰면 '조건부 GAN + GAT'. CGAN+GAT 논문(10.1007/s10614-025-11219-1)은
          초록만 읽었으므로 그 논문의 구현이 아니고, 초록의 조합(조건부 GAN으로 만든 양성 + GAT)을 Joint v2 방식으로 학습한 것이다
네 가지 모두 논문의 재현이 아니다. 양방향, 폭 32, 이웃 12 · 6건, 앞선 날의 거래만 쓰는 조건은 우리 것이다.

나머지(공통 부분의 초기 가중치, 배치 순서, 덧붙인 양성, 학습률, 에폭, 선택 규칙)는 adv_train.py(Joint v2)를 그대로 쓴다.
비교: 같은 시드에서 [variant, --arm gine] - [Joint v2의 gine] = 기법을 넣은 효과.  파라미터 수가 달라지므로 함께 적는다.
사용: python variant_train.py --variant salt --arm gine --seed 42 --cache work/data/ID --run runs/ID --out variants/salt     검사만: --check
"""
import sys
from pathlib import Path

ARGV = sys.argv[1:]
CHECK = '--check' in ARGV
ARGV = [x for x in ARGV if x != '--check']
i = ARGV.index('--variant')
VARIANT = ARGV[i + 1]
del ARGV[i:i + 2]
assert VARIANT in ('multi', 'temp', 'salt', 'gat')
sys.argv = sys.argv[:1]
sys.path[:0] = [str(Path.cwd()), str(Path(__file__).parent)]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from numba import njit  # noqa: E402
from torch import nn  # noqa: E402
from torch_geometric.utils import softmax  # noqa: E402
import fast_run as fast  # noqa: E402
from experiments.bank_detection.storage import checksum  # noqa: E402
from whiteeye_all_bank import run as R  # noqa: E402


@njit(cache=True)
def pair_up(source, target):
    """받는 계좌가 같은 거래가 이어져 있으므로 그 안에서만 같은 보낸 계좌를 찾는다(계좌마다 12건 이하)."""
    group, first, begin = np.empty(len(source), np.int64), np.empty(len(source), np.int64), 0
    count = 0
    for i in range(len(source)):
        if target[i] != target[begin]:
            begin = i
        j = begin
        while source[j] != source[i]:
            j += 1
        if j == i:
            first[count] = i
            group[i] = count
            count += 1
        else:
            group[i] = group[j]
    return group, first[:count]


plain_sample, plain_graph, drawn = fast.sample, fast.fast_graph, []


def sample(*q):
    out = plain_sample(*q)
    drawn.append(pair_up(out[0], out[1]))
    return out


def grouped_graph(self, rows, day, fanout, seed, device):
    drawn.clear()
    ends, profile, layers, numeric, category = plain_graph(self, rows, day, fanout, seed, device)
    for i, (group, first) in enumerate(drawn):
        direction = layers[len(layers) - 1 - i // 2][i % 2]
        direction.group = torch.as_tensor(group, device=device)
        direction.pairs = direction.edges[:, torch.as_tensor(first, device=device)]
    return ends, profile, layers, numeric, category


def spread(x, group, count):
    """묶음마다 건수, 평균, 최소, 최대, 표준편차. 비어 있는 묶음은 0."""
    index, zero = group[:, None].expand_as(x), torch.zeros(count, x.shape[1], device=x.device)
    size = torch.zeros(count, device=x.device).index_add_(0, group, torch.ones(len(x), device=x.device))[:, None]
    mean = zero.index_add(0, group, x) / size.clamp_min(1)
    square = zero.index_add(0, group, (x - mean[group]) ** 2) / size.clamp_min(1)
    low, high = (zero.scatter_reduce(0, index, x, how, include_self=False) for how in ('amin', 'amax'))
    return size, torch.cat((mean, low, high, (square + 1e-6).sqrt() - 1e-3), dim=1)


class Pool(nn.Module):
    """multi: 한 쌍의 거래 여러 건을 한 벡터로."""

    def __init__(self, width):
        super().__init__()
        self.mix = nn.Sequential(nn.Linear(4 * width + 1, width), nn.ReLU(), nn.Linear(width, width))

    def forward(self, x, group, count):
        size, stats = spread(x, group, count)
        return self.mix(torch.cat((stats, torch.log1p(size)), dim=1))


class Recent(nn.Module):
    """temp: 원래 GINEConv의 식에서 이웃 거래마다 1 + softmax(시각)을 곱한다."""

    def __init__(self, conv):
        super().__init__()
        self.conv, self.days = conv, None

    def forward(self, nodes, edges, attrs):
        weight, attrs = 1 + softmax(-self.days, edges[1], num_nodes=len(nodes)), self.conv.lin(attrs)
        total = torch.zeros_like(nodes).index_add(0, edges[1], weight[:, None] * (nodes[edges[0]] + attrs).relu())
        return self.conv.nn((1 + self.conv.eps) * nodes + total)


class Salt(nn.Module):
    """salt: 통계 경로와 어텐션 경로를 이전 표현과 함께 섞는다."""

    def __init__(self, width, heads=4):
        super().__init__()
        self.heads = heads
        self.edge = nn.Linear(width, width, bias=False)
        self.stat = nn.Sequential(nn.Linear(width * 13, width), nn.ReLU(), nn.Linear(width, width))
        self.query, self.key = (nn.Parameter(nn.init.xavier_uniform_(torch.empty(heads, width // heads))) for _ in range(2))
        self.receive, self.send = (nn.Linear(width, width, bias=False) for _ in range(2))
        self.fusion = nn.Sequential(nn.Linear(width * 3, width), nn.ReLU(), nn.Linear(width, width))
        self.register_buffer('usual', torch.ones(()))         # 학습 그래프에서 log(거래 수 + 1)의 평균

    def forward(self, nodes, edges, attrs):
        send, receive = edges
        message = nodes[send] + self.edge(attrs)
        size, stats = spread(message, receive, len(nodes))
        log = torch.log1p(size)
        summary = torch.cat((stats, stats * log / self.usual, stats * self.usual / log.clamp_min(1e-2)), dim=1)
        shape = (-1, self.heads, nodes.shape[1] // self.heads)
        value = self.send(message).view(shape)
        score = (self.query * self.receive(nodes).view(shape)[receive]).sum(-1) + (self.key * value).sum(-1)
        alpha = softmax(nn.functional.leaky_relu(score, .2), receive, num_nodes=len(nodes))
        attention = torch.zeros(len(nodes), *shape[1:], device=nodes.device).index_add(0, receive, alpha[..., None] * value).flatten(1)
        return self.fusion(torch.cat((nodes, self.stat(torch.cat((nodes, summary), dim=1)), attention), dim=1))


class Variant(R.GNN):
    def __init__(self, data, kind, args, seed, device):
        super().__init__(data, 'gat' if VARIANT == 'gat' else kind, args, seed, device)
        model, levels = self.model, range(len(args.fanout))
        # 앞의 가중치는 원래 모델과 같은 값으로 만들어진 뒤다. 바꾸는 층만 새로 만든다
        if VARIANT == 'multi':
            model.pair_pool = nn.ModuleList(nn.ModuleList(Pool(model.width) for _ in range(2)) for _ in levels).to(device)
            model.kind = 'mega'          # GraphEncoder.encode의 두 단계 경로(합성곱은 GINEConv 그대로)
        if VARIANT == 'temp':
            model.convs = nn.ModuleList(nn.ModuleList(Recent(conv) for conv in pair) for pair in model.convs)
        if VARIANT == 'salt':
            model.convs = nn.ModuleList(nn.ModuleList(Salt(model.width) for _ in range(2)) for _ in levels).to(device)
            logs = [[[], []] for _ in levels]
            rng = np.random.default_rng(20261215)
            for day, pool in data.train_by_day.items():                      # 9/1~6 학습 거래에서만
                for _ in range(5):
                    graph = data.batch_graph(rng.choice(pool, 512, replace=False), int(day), args.fanout, seed, device)
                    for depth, directions in enumerate(graph[2]):
                        for side, d in enumerate(directions):
                            logs[depth][side].append(torch.log1p(torch.bincount(d.edges[1], minlength=len(graph[1])).float()))
            for depth in levels:
                for side in range(2):
                    model.convs[depth][side].usual.fill_(float(torch.cat(logs[depth][side]).mean()))
        if VARIANT == 'temp':
            encode = model.encode

            def timed(target, graph):
                days = torch.expm1(graph[3][:, 2] * 10) / 1440              # 거래가 일어난 뒤 지난 날수
                for pair, directions in zip(model.convs, graph[2]):
                    for conv, d in zip(pair, directions):
                        conv.days = days[d.rows]
                return encode(target, graph)
            model.encode = timed


if VARIANT == 'multi':
    fast.sample, fast.fast_graph = sample, grouped_graph
Base, R.GNN = R.GNN, Variant
path = Path(__file__).with_name('adv_train.py')
code = path.read_text(encoding='utf-8')
old = "'model': 'GINe+GAN Joint v2'"
assert code.count(old) == 1
code = code.replace(old, f"'model': 'GINe 변형 {VARIANT}', 'variant': '{VARIANT}', 'variant_code': '{checksum(Path(__file__))}'")
if CHECK:
    stop = 'folder, guard = run_lock.claim('
    assert code.count(stop) == 1
    code = code[:code.index(stop)]
sys.argv = [str(path), *ARGV]
space = {'__file__': str(path), '__name__': '__main__'}
exec(compile(code, str(path), 'exec'), space)
if CHECK:
    data, args, cpu = space['data'], space['args'], torch.device('cpu')
    rng = np.random.default_rng(3)
    one, two = Variant(data, 'gine', args, 42, cpu), Variant(data, 'gine', args, 42, cpu)
    base = Base(data, 'gat' if VARIANT == 'gat' else 'gine', args, 42, cpu)
    x, y = base.model.state_dict(), {k.replace('.conv.', '.'): v for k, v in one.model.state_dict().items()}
    shared = [k for k in x if k in y and x[k].shape == y[k].shape]
    count = [sum(p.numel() for p in m.model.parameters()) for m in (base, one)]
    print(f'{VARIANT} 파라미터 {count[0]} → {count[1]}, 공통 가중치 {len(shared)}/{len(x)}개 같음', all(torch.equal(x[k], y[k]) for k in shared),
          '두 번 만들어도 같음', all(torch.equal(v, two.model.state_dict()[k]) for k, v in one.model.state_dict().items()))
    if VARIANT == 'multi':
        total = np.zeros(3)
        for day, pool in data.train_by_day.items():
            for layer in grouped_graph(data, rng.choice(pool, 512, replace=False), int(day), args.fanout, 42, cpu)[2]:
                for d in layer:
                    pairs, inverse, n = np.unique(d.edges.numpy().T, axis=0, return_inverse=True, return_counts=True)
                    assert d.pairs.shape[1] == len(pairs) and torch.equal(d.pairs[:, d.group], d.edges)
                    total += len(d.group), len(pairs), (n[inverse.reshape(-1)] > 1).sum()
        print(f'묶기가 np.unique와 같음: 거래 {total[0]:.0f} → 묶음 {total[1]:.0f}, 두 건 이상 {total[2] / total[0]:.1%}')
    day, pool = max(data.train_by_day.items())
    rows = rng.choice(pool, 256, replace=False)
    one.model.eval()
    with torch.no_grad():
        target, graph = torch.as_tensor(data.tabular(rows, one_hot=True)), data.batch_graph(rows, int(day), args.fanout, 42, cpu)
        want = one.model(target, graph)
        if VARIANT == 'temp':                                                # 가중치를 1로 두면 원래 GINe와 같아야 한다
            real_softmax = softmax
            globals()['softmax'] = lambda s, *q, **k: torch.zeros_like(s)
            base.model.eval()
            print('가중치를 1로 두면 GINe와 같음, 최대 차이', float((one.model(target, graph) - base.model(target, graph)).abs().max()))
            globals()['softmax'] = real_softmax
        if VARIANT in ('salt', 'temp'):                                      # 이웃 거래의 순서를 바꿔도 같은 값
            for directions in graph[2]:
                for d in directions:
                    order = torch.randperm(d.rows.numel())
                    d.edges, d.rows = d.edges[:, order], d.rows[order]
            print('거래 순서를 바꿔도 같은 값, 최대 차이', float((one.model(target, graph) - want).abs().max()))
    if VARIANT == 'salt':
        print('log(거래 수 + 1) 평균', [[round(float(c.usual), 3) for c in pair] for pair in one.model.convs])
    one.model.train()
    one.model(target, data.batch_graph(rows, int(day), args.fanout, 42, cpu)).square().mean().backward()
    print('기울기가 없는 층', [k for k, p in one.model.named_parameters() if p.grad is None or not p.grad.abs().sum()])
