"""Kaggle T4 runner: GINe with readout=gated_bins (numeric encoding study, 12/15)."""
import hashlib, shutil, subprocess, sys
from pathlib import Path
from zipfile import ZipFile
VARIANT = 'gated_bins'
HASHES = {
    'HI-Small_Trans.csv': 'b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040',
    'curves_code.bin': 'cbd70ec30b0dc1313fd82d596a94db3b2c0e5637faf32d95ee9a6621d370a8e6',
    'eval_val.parquet': 'f4a2c7effd16b02b1620d9f785cf3ab9b25742bec168c9d54eb1214add30f6ec',
}
def find(name):
    hits = [p for p in Path('/kaggle/input').rglob(name) if p.is_file()]
    if len(hits) != 1:
        raise SystemExit(f'{name}: expected one file, found {hits}')
    if name in HASHES:
        with hits[0].open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != HASHES[name]:
                raise SystemExit(f'{name}: SHA256 mismatch')
    print('input ok', hits[0], flush=True)
    return hits[0]
raw, train, val, archive = (find(n) for n in ('HI-Small_Trans.csv', 'eval_train.parquet', 'eval_val.parquet', 'curves_code.bin'))
work, out = Path('/tmp/code'), Path(f'/kaggle/working/results_{VARIANT}')
out.mkdir(parents=True, exist_ok=True)
with ZipFile(archive) as z:
    z.extractall(work)
run_py = work / 'whiteeye_all_bank/run.py'
OLD = """        self.model = GraphEncoder('gin' if kind == 'gine' else 'gat', 52 + sum(data.category_sizes),
                                  data.category_sizes, [None] * len(args.fanout), width, .28, True).to(device)"""
NEW = """        boundaries = None
        if VARIANT == 'gated_bins':
            rng = np.random.default_rng(0)
            sample = np.sort(rng.choice(data.train, size=min(500_000, len(data.train)), replace=False))
            q = np.quantile(np.asarray(data.a['features'][sample]), np.linspace(0, 1, 17), axis=0).T
            boundaries = torch.as_tensor(np.maximum.accumulate(q, axis=1).astype(np.float32))
        self.model = GraphEncoder('gin' if kind == 'gine' else 'gat', 52 + sum(data.category_sizes),
                                  data.category_sizes, [None] * len(args.fanout), width, .28, True,
                                  readout=VARIANT, boundaries=boundaries).to(device)"""
text = run_py.read_text(encoding='utf-8')
assert text.count(OLD) == 1, 'patch target not found'
text = text.replace(OLD, NEW).replace('MODELS = (', f'VARIANT = {VARIANT!r}\nMODELS = (', 1)
run_py.write_text(text, encoding='utf-8')
(out / 'patched_run.py').write_text(text, encoding='utf-8')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], cwd=work, check=True)
cmd = [sys.executable, '-u', '-m', 'whiteeye_all_bank.run', '--raw', str(raw), '--group-train', str(train),
       '--group-val', str(val), '--output', str(out), '--local', '/tmp/work', '--reuse-cache', '/tmp/no_cache',
       '--models', 'gine', '--seeds', '42', '43', '44', '--epochs', '12', '--patience', '3', '--trees', '600',
       '--record-train-ap']
with (out / 'training.log').open('a', encoding='utf-8', buffering=1) as log:
    with subprocess.Popen(cmd, cwd=work, text=True, encoding='utf-8', stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
        for line in p.stdout:
            print(line, end='', flush=True)
            log.write(line)
shutil.rmtree(out / 'cache', ignore_errors=True)
for p_ in out.rglob('models_by_epoch'):
    shutil.rmtree(p_, ignore_errors=True)
if p.returncode:
    raise SystemExit(p.returncode)
