"""Kaggle T4 runner: WhiteEye all-bank learning curves (gine gine_gan)."""
import hashlib, shutil, subprocess, sys
from pathlib import Path
from zipfile import ZipFile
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
work, out = Path('/tmp/code'), Path('/kaggle/working/results_curves_v1')
out.mkdir(parents=True, exist_ok=True)
with ZipFile(archive) as z:
    z.extractall(work)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], cwd=work, check=True)
# Same arguments as Run_Graph_Curves.ipynb. /tmp/no_cache does not exist, so the cache is rebuilt.
cmd = [sys.executable, '-u', '-m', 'whiteeye_all_bank.run', '--raw', str(raw), '--group-train', str(train),
       '--group-val', str(val), '--output', str(out), '--local', '/tmp/work', '--reuse-cache', '/tmp/no_cache',
       '--models', 'gine', 'gine_gan', '--seeds', '42', '43', '44', '--epochs', '12', '--patience', '3', '--trees', '600',
       '--gan-epochs', '24', '--head-epochs', '12', '--record-train-ap']
with (out / 'training_gine.log').open('a', encoding='utf-8', buffering=1) as log:
    with subprocess.Popen(cmd, cwd=work, text=True, encoding='utf-8', stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
        for line in p.stdout:
            print(line, end='', flush=True)
            log.write(line)
shutil.rmtree(out / 'cache', ignore_errors=True)
if p.returncode:
    raise SystemExit(p.returncode)
