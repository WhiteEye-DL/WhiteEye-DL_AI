"""Kaggle T4 x2: four GINe variants in parallel, two per GPU (12/15 numeric/paper study)."""
import hashlib, os, shutil, subprocess, sys, time
from pathlib import Path
from zipfile import ZipFile
PATCHES = '"""Env-driven patches for the 12/14 GINe code: WE_READOUT, WE_PORTS, WE_EGO."""\nfrom pathlib import Path\n\ndef sub(path, old, new):\n    t = path.read_text(encoding=\'utf-8\')\n    assert t.count(old) == 1, f\'{path.name}: target not unique: {old[:60]!r}\'\n    path.write_text(t.replace(old, new), encoding=\'utf-8\')\n\nPORT_FN = \'\'\'\ndef port_features(a):\n    """Multi-GNN port numbers (Egressy et al. 2024, Sec. 4.2): per view node, rank each counterparty by the\n    earliest timestamp of their pair. Only earlier pairs affect a rank, so no future information enters."""\n    src = np.asarray(a[\'src\'], dtype=np.int64); dst = np.asarray(a[\'dst\'], dtype=np.int64)\n    t = np.asarray(a[\'t\'], dtype=np.int64)\n    n = int(max(src.max(), dst.max())) + 1\n    pairs, inverse = np.unique(src * n + dst, return_inverse=True)\n    first = np.full(len(pairs), np.iinfo(np.int64).max); np.minimum.at(first, inverse, t)\n    def rank(owner):\n        order = np.lexsort((pairs, first, owner))\n        sorted_owner = owner[order]\n        start = np.r_[0, np.flatnonzero(np.diff(sorted_owner)) + 1]\n        within = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))\n        result = np.empty(len(order), dtype=np.int64); result[order] = within\n        return result\n    in_port, out_port = rank(pairs % n)[inverse], rank(pairs // n)[inverse]\n    return (np.log1p(np.column_stack((in_port, out_port))) / 4).astype(np.float32)\n\'\'\'\n\ndef apply(code: Path):\n    g = code / \'experiments/bank_detection/graph.py\'\n    d = code / \'whiteeye_all_bank/data.py\'\n    r = code / \'whiteeye_all_bank/run.py\'\n    sub(g, \'import numpy as np\\n\', "import os\\nimport numpy as np\\nPORTS = os.environ.get(\'WE_PORTS\') == \'1\'\\nEGO = os.environ.get(\'WE_EGO\') == \'1\'\\n")\n    sub(g, \'self.edge_projection = nn.Linear(3 + 8 * len(categories), width)\',\n           \'self.edge_projection = nn.Linear(3 + 2 * PORTS + 8 * len(categories), width)\\n\'\n           \'        self.ego = nn.Parameter(torch.zeros(width)) if EGO else None\')\n    sub(g, \'            nodes = nodes + self.profile_projection(profile)\\n\',\n           \'            nodes = nodes + self.profile_projection(profile)\\n\'\n           \'        if self.ego is not None:\\n\'\n           \'            mark = torch.zeros(len(profile), 1, device=profile.device, dtype=nodes.dtype)\\n\'\n           \'            mark[endpoints.reshape(-1)] = 1\\n\'\n           \'            nodes = nodes + mark * self.ego\\n\')\n    sub(d, \'import torch\\n\', "import torch\\nimport os\\nPORTS = os.environ.get(\'WE_PORTS\') == \'1\'\\n" + PORT_FN)\n    sub(d, \'        self.eye = [np.eye(n, dtype=np.float32) for n in self.category_sizes]\\n\',\n           \'        self.eye = [np.eye(n, dtype=np.float32) for n in self.category_sizes]\\n\'\n           \'        self.ports = port_features(self.a) if PORTS else None\\n\')\n    sub(d, "        attributes = np.column_stack((a[\'features\'][ids, :2], np.log1p(age) / 10)).astype(np.float32)\\n",\n           "        attributes = np.column_stack((a[\'features\'][ids, :2], np.log1p(age) / 10)).astype(np.float32)\\n"\n           "        if self.ports is not None:\\n"\n           "            attributes = np.column_stack((attributes, self.ports[ids]))\\n")\n    old = """        self.model = GraphEncoder(\'gin\' if kind == \'gine\' else \'gat\', 52 + sum(data.category_sizes),\n                                  data.category_sizes, [None] * len(args.fanout), width, .28, True).to(device)"""\n    new = """        readout = __import__(\'os\').environ.get(\'WE_READOUT\', \'concat\')\n        boundaries = None\n        if readout == \'gated_bins\':\n            rng = np.random.default_rng(0)\n            sample = np.sort(rng.choice(data.train, size=min(500_000, len(data.train)), replace=False))\n            q = np.quantile(np.asarray(data.a[\'features\'][sample]), np.linspace(0, 1, 17), axis=0).T\n            boundaries = torch.as_tensor(np.maximum.accumulate(q, axis=1).astype(np.float32))\n        self.model = GraphEncoder(\'gin\' if kind == \'gine\' else \'gat\', 52 + sum(data.category_sizes),\n                                  data.category_sizes, [None] * len(args.fanout), width, .28, True,\n                                  readout=readout, boundaries=boundaries).to(device)"""\n    sub(r, old, new)\n'
HASHES = {
    'HI-Small_Trans.csv': 'b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040',
    'curves_code.bin': 'cbd70ec30b0dc1313fd82d596a94db3b2c0e5637faf32d95ee9a6621d370a8e6',
    'eval_val.parquet': 'f4a2c7effd16b02b1620d9f785cf3ab9b25742bec168c9d54eb1214add30f6ec',
}
VARIANTS = {  # name: env. All other settings equal to the 12/14 GINe run 3ae574ead72a8510
    'gated':     {'WE_READOUT': 'gated'},
    'ports':     {'WE_PORTS': '1'},
    'ego':       {'WE_EGO': '1'},
    'ports_ego': {'WE_PORTS': '1', 'WE_EGO': '1'},
}
def find(name):
    hits = [p for p in Path('/kaggle/input').rglob(name) if p.is_file()]
    if len(hits) != 1:
        raise SystemExit(f'{name}: expected one file, found {hits}')
    if name in HASHES:
        with hits[0].open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != HASHES[name]:
                raise SystemExit(f'{name}: SHA256 mismatch')
    return hits[0]
print(subprocess.run('nvidia-smi -L; nproc; free -g | head -2', shell=True, text=True, capture_output=True).stdout, flush=True)
gpus = subprocess.run('nvidia-smi -L', shell=True, text=True, capture_output=True).stdout.count('GPU ')
raw, train, val, archive = (find(n) for n in ('HI-Small_Trans.csv', 'eval_train.parquet', 'eval_val.parquet', 'curves_code.bin'))
work, out, tmp = Path('/tmp/code'), Path('/kaggle/working/results'), Path('/kaggle/temp')
out.mkdir(parents=True, exist_ok=True); tmp.mkdir(parents=True, exist_ok=True)
with ZipFile(archive) as z:
    z.extractall(work)
ns = {}; exec(PATCHES, ns); ns['apply'](work)
(out / 'patches.py').write_text(PATCHES, encoding='utf-8')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], cwd=work, check=True)
base = [sys.executable, '-u', '-m', 'whiteeye_all_bank.run', '--raw', str(raw), '--group-train', str(train), '--group-val', str(val)]
t = time.time()
subprocess.run(base + ['--output', str(tmp / 'prep'), '--local', str(tmp / 'l0'), '--prepare-only'], cwd=work, check=True)
print('prepare', round(time.time() - t), 's', flush=True)
procs = {}
for i, (name, env) in enumerate(VARIANTS.items()):
    folder = out / f'results_{name}'; folder.mkdir(parents=True, exist_ok=True)
    cmd = base + ['--output', str(folder), '--local', str(tmp / f'l_{name}'), '--reuse-cache', str(tmp / 'prep' / 'cache'),
                  '--models', 'gine', '--seeds', '42', '43', '44', '--epochs', '12', '--patience', '3', '--trees', '600',
                  '--record-train-ap']
    log = open(folder / 'training.log', 'a', encoding='utf-8')
    procs[name] = (subprocess.Popen(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, **env, 'CUDA_VISIBLE_DEVICES': str(i % max(gpus, 1)), 'OMP_NUM_THREADS': '1'}), log)
    print(f'start {name} on GPU {i % max(gpus, 1)}', flush=True)
    time.sleep(30)
last = 0
while any(p.poll() is None for p, _ in procs.values()):
    if time.time() - last > 900:
        last = time.time()
        for name in VARIANTS:
            lines = [l for l in (out / f'results_{name}' / 'training.log').read_text(errors='replace').splitlines() if 'epoch' in l]
            print(f'{(time.time() - t) / 3600:.2f}h {name}:', ' | '.join(lines[-3:]), flush=True)
    time.sleep(30)
codes = {name: p.returncode for name, (p, _) in procs.items()}
print('exit codes', codes, flush=True)
for p_ in out.rglob('models_by_epoch'):
    shutil.rmtree(p_, ignore_errors=True)
for p_ in out.rglob('cache'):
    shutil.rmtree(p_, ignore_errors=True)
for name, c in codes.items():
    if c:
        print(name, (out / f'results_{name}' / 'training.log').read_text(errors='replace')[-3000:])
if any(codes.values()):
    raise SystemExit(1)
