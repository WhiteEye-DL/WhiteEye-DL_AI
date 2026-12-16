"""은행 시야의 PyG GAT·GINE·MEGA 계열 거래 인코더."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATConv, GINEConv, PNAConv
from torch_geometric.nn.aggr import DegreeScalerAggregation

AGG = ['mean', 'min', 'max', 'std']
SCALE = ['identity', 'amplification', 'attenuation']


@dataclass
class Direction:
    edges: torch.Tensor
    rows: torch.Tensor
    pairs: torch.Tensor
    group: torch.Tensor


class HistoricalGraph:
    """과거 날짜만 조회한다. Hop별로 전체 이력을 다시 층화 표본화한다."""

    def __init__(self, data, fanout, seed):
        self.a = data.a
        self.fanout, self.seed = tuple(fanout), seed
        self.n = len(self.a['local_node'])
        end = int(self.a['day'][-1]) + 1
        self.offsets = np.searchsorted(self.a['day'], np.arange(end + 1))
        self.first_seen = np.full(self.n, end, dtype=np.int32)
        self.train_days = np.unique(self.a['day'][data.rows['train']])
        self.index = []
        for endpoint in ('dst', 'src'):
            nodes = self.a[endpoint]
            ptr = np.r_[0, np.bincount(nodes, minlength=self.n).cumsum()]
            self.index.append((endpoint, ptr[:-1], np.argsort(nodes, kind='stable').astype(np.int32)))
            np.minimum.at(self.first_seen, nodes, self.a['day'])

    @lru_cache(maxsize=12)
    def tables(self, day, limit):
        end = self.offsets[day]
        samples = []
        for direction, (endpoint, start_rows, order) in enumerate(self.index):
            degree = np.bincount(self.a[endpoint][:end], minlength=self.n)
            table = np.full((self.n, limit), -1, dtype=np.int32)
            for slot in range(limit):
                rng = np.random.default_rng([self.seed, day, direction, limit, slot])
                lower = degree * slot // limit
                upper = degree * (slot + 1) // limit
                # 계좌 이력이 짧으면 모든 간선을 보존한다.
                take = (degree > limit) | (degree > slot)
                chosen = np.where(degree > limit, lower + (rng.random(self.n) * (upper - lower)).astype(int), slot)
                table[take, slot] = order[start_rows[take] + chosen[take]]
            if (table >= end).any():
                raise RuntimeError('메시지 그래프에서 당일·미래 거래를 찾았습니다.')
            samples.append(table)
        return tuple(samples)

    @lru_cache(maxsize=8)
    def profile(self, day):
        """자행 입·출금으로 관측 가능한 상대 계좌의 거래 활동을 요약한다."""
        before = self.offsets[day]
        a = self.a
        src, dst = a['src'][:before], a['dst'][:before]
        pairs = np.unique(src.astype(np.int64) * self.n + dst)
        sizes = [np.bincount(ids, minlength=self.n) for ids in (src, dst, pairs // self.n, pairs % self.n)]
        return np.column_stack((a['local_node'], np.log1p(np.column_stack(sizes)) / 4)).astype(np.float32)

    def degree_histograms(self, grouped):
        """학습일 표본에서 방향별 쌍 크기와 이웃 차수의 스케일을 적합한다."""
        maximum = max(self.fanout)
        all_histograms = []
        for limit in reversed(self.fanout):
            hist = np.zeros((2, 2, maximum + 1), dtype=np.int64)
            for day in self.train_days:
                for side, (table, endpoint) in enumerate(zip(self.tables(day, limit), ('src', 'dst'))):
                    owner, slot = np.nonzero(table >= 0)
                    neighbor = self.a[endpoint][table[owner, slot]]
                    if grouped:
                        key = owner.astype(np.int64) * self.n + neighbor
                        pairs, counts = np.unique(key, return_counts=True)
                        degree = np.bincount(pairs // self.n, minlength=self.n)
                    else:
                        counts = np.ones(len(owner), dtype=np.int64)
                        degree = np.bincount(owner, minlength=self.n)
                    hist[side, 0] += np.bincount(degree[self.first_seen < day], minlength=maximum + 1)
                    hist[side, 1] += np.bincount(counts, minlength=maximum + 1)
            # 거래 이력이 전혀 없는 방향의 degree 정규화에도 유한한 기준값이 필요하다.
            for direction in hist:
                for counts in direction:
                    if not counts[1:].any():
                        counts[1] = 1
            all_histograms.append(hist)
        return all_histograms

    def batch(self, rows, day, device):
        a = self.a
        endpoints = np.stack((a['src'][rows], a['dst'][rows]))
        centers = np.unique(endpoints)
        sample = []
        for limit in self.fanout:
            directions = []
            for table, node in zip(self.tables(day, limit), ('src', 'dst')):
                view = table[centers]
                owner, slot = np.nonzero(view >= 0)
                ids = view[owner, slot]
                directions.append((np.stack((a[node][ids], centers[owner])), ids))
            sample.append(directions)
            centers = np.union1d(centers, np.concatenate([index[0] for index, _ in directions]))
        edge_ids = np.unique(np.concatenate([ids for layer in sample for _, ids in layer]))

        def tensor(values):
            return torch.from_numpy(values).to(device)

        graph_layers = []
        for side in reversed(sample):
            directions = []
            for index, ids in side:
                local = np.searchsorted(centers, index)
                pairs, groups = np.unique(local.T, axis=0, return_inverse=True)
                directions.append(Direction(tensor(local), tensor(np.searchsorted(edge_ids, ids)),
                                            tensor(pairs.T.copy()), tensor(groups.reshape(-1))))
            graph_layers.append(directions)
        age = (day * 1440 - a['t'][edge_ids]).astype(np.float32)
        attributes = np.column_stack((a['amount'][edge_ids], np.log1p(age) / 10))
        return (tensor(np.searchsorted(centers, endpoints)), tensor(self.profile(day)[centers]),
                graph_layers, tensor(attributes), tensor(a['category'][edge_ids].astype(np.int64)))


class ParallelEdges(nn.Module):
    """방향이 같은 두 계좌 사이에서 PNA 통계로 여러 거래를 묶는다."""

    def __init__(self, width, histogram):
        super().__init__()
        self.aggregate = DegreeScalerAggregation(AGG, SCALE, torch.as_tensor(histogram))
        self.transform = nn.Linear(width * len(AGG) * len(SCALE), width)

    def forward(self, features, group, count):
        order = torch.argsort(group)
        return self.transform(self.aggregate(features[order], index=group[order], dim_size=count))


class GatedTransactionReadout(nn.Module):
    """정형 거래 표현을 보존하고 과거 그래프 표현으로 보정한다."""

    def __init__(self, n_features, width, dropout, boundaries=None):
        super().__init__()
        self.register_buffer('boundaries', boundaries)
        n_piecewise = 0 if boundaries is None else boundaries.shape[0] * (boundaries.shape[1] - 1)
        self.input = nn.Linear(n_features + n_piecewise, width)
        self.residual = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                      nn.SiLU(), nn.Dropout(dropout), nn.Linear(width * 2, width))
        self.tabular_norm = nn.LayerNorm(width)
        self.relationship = nn.Sequential(nn.Linear(4 * width, width), nn.LayerNorm(width), nn.SiLU())
        self.gate = nn.Sequential(nn.Linear(2 * width + 8, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -1.5)

    def tabular(self, transaction):
        if self.boundaries is not None:
            numeric = transaction[:, -len(self.boundaries):, None]
            left = self.boundaries[:, :-1]
            span = self.boundaries[:, 1:] - left
            position = ((numeric - left) / span.clamp_min(1e-6)).clamp(0, 1)
            piecewise = (position * (span > 1e-6)).flatten(1)
            transaction = torch.cat((transaction, piecewise), dim=1)
        original = self.input(transaction)
        return self.tabular_norm(original + self.residual(original))

    def forward(self, transaction, send, receive, history):
        tabular = self.tabular(transaction)
        relation = self.relationship(torch.cat((send, receive, send * receive, (send - receive).abs()), dim=1))
        scale = self.gate(torch.cat((tabular, relation, history), dim=1)).sigmoid()
        observed = (history > 0).any(dim=1, keepdim=True)
        return tabular + observed * scale * relation


class GraphEncoder(nn.Module):
    """계좌 표현 두 개와 현재 거래의 정형 특성으로 거래를 분류한다."""

    def __init__(self, kind, n_features, categories, stats, width, dropout, observed_profile,
                 readout='concat', boundaries=None):
        super().__init__()
        self.kind, self.observed_profile = kind, observed_profile
        self.width, self.dropout = width, nn.Dropout(dropout)
        self.categorical = nn.ModuleList(nn.Embedding(size, 8) for size in categories)
        self.edge_projection = nn.Linear(3 + 8 * len(categories), width)
        self.node_prior = nn.Parameter(torch.zeros(width))
        self.profile_projection = nn.Linear(5, width) if observed_profile else None
        self.convs, self.pair_pool, self.edge_update, self.merge = (nn.ModuleList() for _ in range(4))
        for level, hist in enumerate(stats):
            directional = range(1 if kind == 'pna' else 2)
            self.convs.append(nn.ModuleList(
                self._convolution(kind, width, None if hist is None else hist[i, 0]) for i in directional))
            self.pair_pool.append(nn.ModuleList(
                ParallelEdges(width, hist[i, 1]) for i in directional if kind == 'mega'))
            self.edge_update.append(nn.ModuleList(nn.Sequential(nn.Linear(width * 3, width), nn.ReLU(),
                                                               nn.Linear(width, width))
                                                  for _ in directional if level + 1 < len(stats)))
            self.merge.append(nn.Sequential(nn.Linear(len(directional) * width, width), nn.LayerNorm(width)))
        self.gated_readout = readout in ('gated', 'gated_bins')
        if self.gated_readout:
            self.readout = GatedTransactionReadout(n_features, width, dropout, boundaries)
        else:
            self.readout = nn.Sequential(nn.Linear(n_features + 2 * width, width), nn.LayerNorm(width), nn.ReLU())
        self.classifier = nn.Linear(width, 1)

    @staticmethod
    def _convolution(kind, width, histogram):
        if kind == 'gat':
            return GATConv(width, width // 4, heads=4, edge_dim=width, add_self_loops=False)
        if kind == 'gin':
            return GINEConv(nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width)),
                            edge_dim=width)
        return PNAConv(width, width, AGG, SCALE, torch.as_tensor(histogram), edge_dim=width)

    def encode(self, target, graph):
        endpoints, profile, layers, numeric, categories = graph
        attrs = self.edge_projection(torch.cat([numeric, *[emb(categories[:, i])
                                                            for i, emb in enumerate(self.categorical)]], dim=1))
        nodes = self.node_prior.expand(len(profile), -1)
        if self.profile_projection is not None:
            nodes = nodes + self.profile_projection(profile)
        streams = [attrs, attrs]
        for depth, directions in enumerate(layers):
            states, pairs_per_direction = [], []
            for side, (conv, direction) in enumerate(zip(self.convs[depth], directions)):
                old = streams[side][direction.rows]
                if self.kind == 'mega' and len(old):
                    pairs = self.pair_pool[depth][side](old, direction.group, direction.pairs.shape[1])
                    states.append(conv(nodes, direction.pairs, pairs))
                    pairs_per_direction.append(pairs[direction.group])
                else:
                    states.append(conv(nodes, direction.edges, old))
                    pairs_per_direction.append(None)
            nodes = (nodes + self.dropout(self.merge[depth](torch.cat(states, dim=1)).relu())) / 2
            for side, (update, direction) in enumerate(zip(self.edge_update[depth], directions)):
                if direction.rows.numel():
                    src, dst = direction.edges
                    old = streams[side][direction.rows]
                    context = pairs_per_direction[side] if self.kind == 'mega' else nodes[dst]
                    new = (old + update(torch.cat((nodes[src], context, old), dim=1))) / 2
                    streams[side] = streams[side].index_copy(0, direction.rows, new)
        send, receive = endpoints
        if self.gated_readout:
            history = torch.cat((profile[send, 1:], profile[receive, 1:]), dim=1)
            return self.readout(target, nodes[send], nodes[receive], history)
        return self.readout(torch.cat((target, nodes[send], nodes[receive]), dim=1))

    def forward(self, target, graph):
        return self.classifier(self.dropout(self.encode(target, graph))).squeeze(1)
