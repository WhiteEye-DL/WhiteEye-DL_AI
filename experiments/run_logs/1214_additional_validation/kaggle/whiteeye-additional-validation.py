"""Kaggle T4 runner: WhiteEye additional validation (rank + components) on main run 3ae574ead72a8510."""
import hashlib, shutil, subprocess, sys
from pathlib import Path
from zipfile import ZipFile
HASHES = {
    'HI-Small_Trans.csv': 'b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040',
    'addval_code.bin': 'a92f6fa6465a30357bf045510ab17eb4c5b51d31150520a25f4cdcbea6b63de0',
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
archive = find('addval_code.bin')
inputs = Path('/tmp/inputs'); inputs.mkdir()
for n in ('HI-Small_Trans.csv', 'eval_train.parquet', 'eval_val.parquet'):
    (inputs / n).symlink_to(find(n))
runs = [p for p in Path('/kaggle/input').rglob('3ae574ead72a8510') if p.is_dir()]
if len(runs) != 1:
    raise SystemExit(f'main run: {runs}')
print('main run', runs[0], 'embedding blocks', len(list(runs[0].rglob('embeddings/**/*.npz'))), flush=True)
work, out = Path('/tmp/code'), Path('/kaggle/working/whiteeye_additional_results')
out.mkdir(parents=True)
with ZipFile(archive) as z:
    z.extractall(work)
with ZipFile(work / 'WhiteEye_Training_Curves_Code.zip') as z:
    z.extractall(work)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], cwd=work, check=True)
cmd = [sys.executable, '-u', 'run_validation.py', '--mode', 'both', '--device', 'cuda', '--main-run', str(runs[0]),
       '--inputs', str(inputs), '--output', str(out), '--scratch', '/tmp/work']
with (out / 'run.log').open('a', encoding='utf-8', buffering=1) as log:
    with subprocess.Popen(cmd, cwd=work, text=True, encoding='utf-8', stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
        for line in p.stdout:
            print(line, end='', flush=True)
            log.write(line)
shutil.rmtree(out / 'cache', ignore_errors=True)
if p.returncode:
    raise SystemExit(p.returncode)
