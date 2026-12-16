"""Kaggle T4 runner for the shared WhiteEye all-bank GAT study (seeds 42 43 44)."""
import hashlib, shutil, subprocess, sys
from pathlib import Path
from zipfile import ZipFile

RUN_ID = 'f20a02554eb48154'
HASHES = {
    'HI-Small_Trans.csv': 'b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040',
    'study_zip.bin': 'b4e9fc368d5dee65f8bc885ebad1844605f27707e3f89c2cae9c89cfcb42b1a8',
}

def find(name):
    hits = [p for p in Path('/kaggle/input').rglob(name) if p.is_file()]
    if len(hits) != 1:
        raise SystemExit(f'{name}: expected one file, found {hits}')
    if name in HASHES:
        with hits[0].open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != HASHES[name]:
                raise SystemExit(f'{name}: SHA256 mismatch')
    print('input ok', hits[0], hits[0].stat().st_size, flush=True)
    return hits[0]

raw, train, val, code = (find(n) for n in ('HI-Small_Trans.csv', 'eval_train.parquet', 'eval_val.parquet', 'study_zip.bin'))
work, out = Path('/tmp/code'), Path('/kaggle/working/results')
with ZipFile(code) as z:
    z.extractall(work)
slot = out / 'runs' / RUN_ID / 'seed_42/gat/checkpoint'
slot.mkdir(parents=True, exist_ok=True)
for i in range(2):
    shutil.copyfile(find(f'progress_{i}.bin'), slot / f'progress_{i}.pt')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], cwd=work, check=True)
cmd = [sys.executable, '-u', '-m', 'whiteeye_all_bank.run', '--raw', str(raw), '--group-train', str(train),
       '--group-val', str(val), '--output', str(out), '--local', '/tmp/work', '--models', 'gat', '--seeds', '42', '43', '44']
with (out / 'training.log').open('a', encoding='utf-8', buffering=1) as log:
    with subprocess.Popen(cmd, cwd=work, text=True, encoding='utf-8', stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
        for line in p.stdout:
            print(line, end='', flush=True)
            log.write(line)
    code = p.returncode
shutil.rmtree(out / 'cache', ignore_errors=True)  # large, rebuildable
runs = sorted(x.name for x in (out / 'runs').iterdir())
print('run folders', runs, flush=True)
if code or runs != [RUN_ID]:
    raise SystemExit(f'exit={code}, runs={runs}')
