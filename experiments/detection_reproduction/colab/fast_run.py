"""run.py와 같은 학습을 더 빨리 돌린다. 학습 코드는 고치지 않고, 이웃을 뽑는 batch_graph와 tabular만 같은 값을 내는 numba 함수로 바꿔 끼운다.

시작할 때 실제 배치로 원래 함수와 모든 텐서(값, 순서, 자료형)가 같은지 검사하고, 하나라도 다르면 멈춘다.
사용: python fast_run.py <run.py와 같은 인자>      (--check-only: 검사와 속도만 재고 끝냄)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import numpy as np
import torch
from numba import njit

from experiments.bank_detection.graph import Direction
from whiteeye_all_bank import data as D, run as R

original_graph, original_tabular = D.BankViews.batch_graph, D.BankViews.tabular


@njit(cache=True)
def sample(centers, ptr, keys, order, other, cutoff, span, limit, seed_part):
    n = len(centers)
    src, dst, ids = np.empty(n * limit, np.int32), np.empty(n * limit, np.int32), np.empty(n * limit, np.int32)
    m = 0
    for i in range(n):
        c = centers[i]
        lo, hi = ptr[c], ptr[c + 1]
        start, target = lo, np.int64(c) * span + cutoff
        while lo < hi:
            mid = (lo + hi) // 2
            if keys[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        degree = np.int64(lo - start)
        for slot in range(min(limit, degree)):
            if degree > limit:
                lower, upper = degree * slot // limit, degree * (slot + 1) // limit
                h = np.uint64(np.int64(c) + 1) * np.uint64(2_654_435_761) + np.uint64((slot + 1) * 1_013_904_223 + seed_part)
                h ^= h >> np.uint64(16)
                offset = lower + np.int64(h % np.uint64(max(1, upper - lower)))
            else:
                offset = slot
            e = order[start + offset]
            src[m], dst[m], ids[m] = other[e], c, e
            m += 1
    return src[:m], dst[:m], ids[:m]


@njit(cache=True)
def mark(values, stamp, tag, out, m):
    """처음 보는 값만 out에 더한다."""
    for v in values:
        if stamp[v] != tag:
            stamp[v] = tag
            out[m] = v
            m += 1
    return m


@njit(cache=True)
def place(values, position):
    for i in range(len(values)):
        position[values[i]] = i


@njit(cache=True)
def look(values, position):
    out = np.empty(len(values), np.int64)
    for i in range(len(values)):
        out[i] = position[values[i]]
    return out


@njit(cache=True)
def degrees(centers, ptr, keys, cutoff, span):
    out = np.empty(len(centers), np.int64)
    for i in range(len(centers)):
        c = centers[i]
        lo, hi = ptr[c], ptr[c + 1]
        start, target = lo, np.int64(c) * span + cutoff
        while lo < hi:
            mid = (lo + hi) // 2
            if keys[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        out[i] = lo - start
    return out


@njit(cache=True)
def gather(features, columns, rows, out, at):
    for i in range(len(rows)):
        r = rows[i]
        for j in range(columns):
            out[i, at + j] = features[r, j]


@njit(cache=True)
def one_hot(category, rows, offsets, out):
    for i in range(len(rows)):
        r = rows[i]
        for j in range(len(offsets)):
            out[i, offsets[j] + category[r, j]] = 1


class Workspace:
    def __init__(self, data):
        self.a = {k: np.asarray(v) for k, v in data.a.items()}
        a = self.a
        n_nodes, n_rows = len(a['node_bank']), len(a['y'])
        self.node_stamp, self.node_at = np.zeros(n_nodes, np.int64), np.empty(n_nodes, np.int32)
        self.edge_stamp, self.edge_at = np.zeros(n_rows, np.int64), np.empty(n_rows, np.int32)
        self.tag = 0
        top = max(int(np.diff(a[f'{k}_ptr_{s}']).max()) for k in ('edge', 'pair') for s in (0, 1))
        # 원래 식과 같은 순서로 계산해 둔 표: log1p(개수)/4, log1p(분)/10
        self.count = (np.log1p(np.arange(top + 1)) / 4).astype(np.float32)
        self.age = (np.log1p(np.arange(D.KEY_SPAN + 1, dtype=np.int32)) / 10).astype(np.float32)
        self.offsets = np.r_[0, np.cumsum(data.category_sizes)[:-1]].astype(np.int64)
        self.width = int(sum(data.category_sizes))


def fast_graph(self, rows, day, fanout, seed, device):
    if not hasattr(self, 'fast'):
        self.fast = Workspace(self)
    w, a = self.fast, self.fast.a
    w.tag += 1
    span, cutoff = D.KEY_SPAN, int(day) * D.MINUTES_IN_DAY
    ends = np.stack((a['src'][rows], a['dst'][rows]))
    room = np.empty(ends.size, np.int32)
    m = mark(ends.ravel(), w.node_stamp, w.tag, room, 0)
    centers = np.sort(room[:m])
    layers = []
    for depth, limit in enumerate(fanout):
        directions = []
        for side, other in enumerate(('src', 'dst')):
            part = seed * 104_729 + int(day) * 65_537 + (depth * 2 + side) * 257
            directions.append(sample(centers, a[f'edge_ptr_{side}'], a[f'edge_keys_{side}'], a[f'edge_order_{side}'], a[other],
                                     cutoff, span, limit, part))
        layers.append(directions)
        room = np.empty(len(centers) + sum(len(d[0]) for d in directions), np.int32)
        room[:len(centers)] = centers
        m = len(centers)
        for source, _, _ in directions:
            m = mark(source, w.node_stamp, w.tag, room, m)
        centers = np.sort(room[:m])
    room, m = np.empty(sum(len(d[2]) for layer in layers for d in layer), np.int32), 0
    for layer in layers:
        for _, _, ids in layer:
            m = mark(ids, w.edge_stamp, w.tag, room, m)
    ids = np.sort(room[:m])
    if (a['day'][ids] >= day).any():
        raise ValueError('A same-day or future edge entered a graph batch.')
    place(centers, w.node_at)
    place(ids, w.edge_at)

    def tensor(values):
        return torch.as_tensor(values, device=device)

    empty = torch.empty(0, device=device, dtype=torch.long)
    graph_layers = [[Direction(tensor(np.stack((look(s, w.node_at), look(d, w.node_at)))), tensor(look(e, w.edge_at)), empty, empty)
                     for s, d, e in layer] for layer in reversed(layers)]
    profile = [w.count[degrees(centers, a[f'{kind}_ptr_{side}'], a[f'{kind}_keys_{side}'], cutoff, span)]
               for kind in ('edge', 'pair') for side in (1, 0)]
    profiles = np.column_stack((a['local_node'][centers].astype(np.float32), *profile))
    attributes = np.empty((len(ids), 3), np.float32)
    gather(a['features'], 2, ids, attributes, 0)
    attributes[:, 2] = w.age[cutoff - a['t'][ids]]
    return (tensor(look(ends.ravel(), w.node_at).reshape(2, -1)), tensor(profiles), graph_layers,
            tensor(attributes), tensor(a['category'][ids].astype(np.int64)))


def fast_tabular(self, rows, one_hot_input=False, one_hot=None):
    if one_hot is not None:
        one_hot_input = one_hot
    if not one_hot_input:
        return original_tabular(self, rows)
    if not hasattr(self, 'fast'):
        self.fast = Workspace(self)
    w, rows = self.fast, np.asarray(rows)
    out = np.zeros((len(rows), w.width + w.a['features'].shape[1]), np.float32)
    hot(w.a['category'], rows, w.offsets, out)
    gather(w.a['features'], w.a['features'].shape[1], rows, out, w.width)
    return out


hot = one_hot


def same(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)


def check(data, batch, fanout, n=24):
    """학습과 검증에서 날짜마다 무작위 배치를 뽑아 원래 함수와 하나하나 비교한다."""
    rng, cpu, times = np.random.default_rng(7), torch.device('cpu'), [0., 0.]
    pools = {**data.train_by_day}
    dev = np.concatenate([s['dev'] for s in data.targets.values()])
    pools.update({int(d): dev[data.a['day'][dev] == d] for d in np.unique(data.a['day'][dev])})
    for i in range(n):
        for day, pool in pools.items():
            rows = rng.choice(pool, min(batch, len(pool)), replace=False)
            seed = int(rng.choice([42, 43, 44]))
            t0 = time.perf_counter()
            x, p = original_graph(data, rows, int(day), fanout, seed, cpu), original_tabular(data, rows, one_hot=True)
            t1 = time.perf_counter()
            y, q = fast_graph(data, rows, int(day), fanout, seed, cpu), fast_tabular(data, rows, one_hot=True)
            t2 = time.perf_counter()
            if i:
                times[0] += t1 - t0
                times[1] += t2 - t1
            pairs = [(x[0], y[0]), (x[1], y[1]), (x[3], y[3]), (x[4], y[4])]
            for left, right in zip(x[2], y[2]):
                for l, r in zip(left, right):
                    pairs += [(l.edges, r.edges), (l.rows, r.rows)]
            bad = [k for k, (l, r) in enumerate(pairs) if not same(l, r)]
            if bad or p.dtype != q.dtype or not np.array_equal(p, q):
                raise SystemExit(f'빠른 샘플러가 원래 함수와 다름: day {day}, 항목 {bad}, 표 {np.array_equal(p, q)}')
    count = max(1, (n - 1) * len(pools))
    print(f'빠른 샘플러 검사 통과: 배치 {n * len(pools)}개 모두 같음. 원래 {times[0] / count * 1000:.1f}ms → {times[1] / count * 1000:.1f}ms', flush=True)


prepare = D.prepare


def checked_prepare(*args, **kwargs):
    data = prepare(*args, **kwargs)
    check(data, 512, [12, 6], 8)
    D.BankViews.batch_graph, D.BankViews.tabular = fast_graph, fast_tabular
    if '--check-only' in FLAGS:
        raise SystemExit(0)
    return data


FLAGS = [a for a in sys.argv if a == '--check-only']
sys.argv = [a for a in sys.argv if a != '--check-only']
R.prepare = checked_prepare
if __name__ == '__main__':
    R.main()
