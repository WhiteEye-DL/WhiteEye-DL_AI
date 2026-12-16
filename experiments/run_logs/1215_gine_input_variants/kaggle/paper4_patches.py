"""Env-driven patches for the 12/14 GINe code: WE_READOUT, WE_PORTS, WE_EGO."""
from pathlib import Path

def sub(path, old, new):
    t = path.read_text(encoding='utf-8')
    assert t.count(old) == 1, f'{path.name}: target not unique: {old[:60]!r}'
    path.write_text(t.replace(old, new), encoding='utf-8')

PORT_FN = '''
def port_features(a):
    """Multi-GNN port numbers (Egressy et al. 2024, Sec. 4.2): per view node, rank each counterparty by the
    earliest timestamp of their pair. Only earlier pairs affect a rank, so no future information enters."""
    src = np.asarray(a['src'], dtype=np.int64); dst = np.asarray(a['dst'], dtype=np.int64)
    t = np.asarray(a['t'], dtype=np.int64)
    n = int(max(src.max(), dst.max())) + 1
    pairs, inverse = np.unique(src * n + dst, return_inverse=True)
    first = np.full(len(pairs), np.iinfo(np.int64).max); np.minimum.at(first, inverse, t)
    def rank(owner):
        order = np.lexsort((pairs, first, owner))
        sorted_owner = owner[order]
        start = np.r_[0, np.flatnonzero(np.diff(sorted_owner)) + 1]
        within = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
        result = np.empty(len(order), dtype=np.int64); result[order] = within
        return result
    in_port, out_port = rank(pairs % n)[inverse], rank(pairs // n)[inverse]
    return (np.log1p(np.column_stack((in_port, out_port))) / 4).astype(np.float32)
'''

def apply(code: Path):
    g = code / 'experiments/bank_detection/graph.py'
    d = code / 'whiteeye_all_bank/data.py'
    r = code / 'whiteeye_all_bank/run.py'
    sub(g, 'import numpy as np\n', "import os\nimport numpy as np\nPORTS = os.environ.get('WE_PORTS') == '1'\nEGO = os.environ.get('WE_EGO') == '1'\n")
    sub(g, 'self.edge_projection = nn.Linear(3 + 8 * len(categories), width)',
           'self.edge_projection = nn.Linear(3 + 2 * PORTS + 8 * len(categories), width)\n'
           '        self.ego = nn.Parameter(torch.zeros(width)) if EGO else None')
    sub(g, '            nodes = nodes + self.profile_projection(profile)\n',
           '            nodes = nodes + self.profile_projection(profile)\n'
           '        if self.ego is not None:\n'
           '            mark = torch.zeros(len(profile), 1, device=profile.device, dtype=nodes.dtype)\n'
           '            mark[endpoints.reshape(-1)] = 1\n'
           '            nodes = nodes + mark * self.ego\n')
    sub(d, 'import torch\n', "import torch\nimport os\nPORTS = os.environ.get('WE_PORTS') == '1'\n" + PORT_FN)
    sub(d, '        self.eye = [np.eye(n, dtype=np.float32) for n in self.category_sizes]\n',
           '        self.eye = [np.eye(n, dtype=np.float32) for n in self.category_sizes]\n'
           '        self.ports = port_features(self.a) if PORTS else None\n')
    sub(d, "        attributes = np.column_stack((a['features'][ids, :2], np.log1p(age) / 10)).astype(np.float32)\n",
           "        attributes = np.column_stack((a['features'][ids, :2], np.log1p(age) / 10)).astype(np.float32)\n"
           "        if self.ports is not None:\n"
           "            attributes = np.column_stack((attributes, self.ports[ids]))\n")
    old = """        self.model = GraphEncoder('gin' if kind == 'gine' else 'gat', 52 + sum(data.category_sizes),
                                  data.category_sizes, [None] * len(args.fanout), width, .28, True).to(device)"""
    new = """        readout = __import__('os').environ.get('WE_READOUT', 'concat')
        boundaries = None
        if readout == 'gated_bins':
            rng = np.random.default_rng(0)
            sample = np.sort(rng.choice(data.train, size=min(500_000, len(data.train)), replace=False))
            q = np.quantile(np.asarray(data.a['features'][sample]), np.linspace(0, 1, 17), axis=0).T
            boundaries = torch.as_tensor(np.maximum.accumulate(q, axis=1).astype(np.float32))
        self.model = GraphEncoder('gin' if kind == 'gine' else 'gat', 52 + sum(data.category_sizes),
                                  data.category_sizes, [None] * len(args.fanout), width, .28, True,
                                  readout=readout, boundaries=boundaries).to(device)"""
    sub(r, old, new)
