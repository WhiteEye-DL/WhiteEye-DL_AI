"""논문 구간 비교 학습을 한 번에 실행한다. 중간에 끊기면 같은 명령을 다시 실행하면 이어서 한다.

Kaggle(GPU T4 x2):  python run_paper_split.py --inputs /kaggle/input --output /kaggle/working/paper_split --seeds 43 44
Colab(T4):          python run_paper_split.py --inputs <입력 폴더> --output /content/drive/MyDrive/paper_split --seeds 43

1. 입력 파일 세 개를 찾고, 원본 CSV가 맞는지 해시로 확인한다.
2. 입력 특성을 한 번만 만든다(첫 실행에서 30~40분).
3. 시드를 GPU 수만큼 동시에 학습한다. GPU 하나에 시드 하나를 맡긴다.
4. 시간 제한이 되면 안전하게 멈춘다. 250번 갱신할 때마다 저장하므로 잃는 양은 적다.
5. 결과를 검사하고 전달용 zip을 만든다.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
RAW_SHA256 = 'b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040'
INPUTS = {'raw': 'HI-Small_Trans.csv', 'group-train': 'eval_train.parquet', 'group-val': 'eval_val.parquet'}
# 학습 종료 시점을 곡선으로 확인하려고 상한을 넉넉히 둔다. 모든 시드에 같은 값을 쓴다
BUDGET = ['--epochs', '20', '--patience', '5', '--trees', '1000', '--head-epochs', '20']
# epoch마다 학습 · 검증의 손실, AP, F1과 모델을 남긴다. 학습 쪽은 평가 은행 세 곳의 9/1~6 거래 전체로 잰다
CURVES = ['--record-train-ap', '--train-ap-size', '300000']
SKIP = ('cache', 'checkpoint', 'head_checkpoint', 'generator_checkpoint', 'embeddings')
DELIVER = ('.pt', '.txt', '.csv', '.json', '.log', '.parquet', '.png')


def parse():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--inputs', type=Path, required=True, help='입력 파일 세 개가 있는 폴더. 하위 폴더까지 찾는다')
    parser.add_argument('--output', type=Path, required=True, help='모델 · 체크포인트 · 결과를 저장하는 폴더')
    parser.add_argument('--work', type=Path, default=Path('/tmp/paper_split'), help='입력 특성을 두는 로컬 폴더')
    parser.add_argument('--seeds', type=int, nargs='+', default=[43, 44])
    parser.add_argument('--models', nargs='+', default=['gine', 'gine_gan', 'gat'], choices=('lightgbm', 'gat', 'gine', 'gine_gan'))
    parser.add_argument('--resume-from', type=Path, help='앞선 실행의 --output 폴더. Kaggle처럼 실행마다 폴더가 새로 생길 때 쓴다')
    parser.add_argument('--hours', type=float, default=11., help='이 시간이 지나면 저장하고 멈춘다')
    return parser.parse_args()


def find_inputs(folder):
    found = {}
    for option, name in INPUTS.items():
        paths = sorted(folder.rglob(name))
        if not paths:
            raise SystemExit(f'입력 파일이 없음: {name} ({folder} 아래를 찾음)')
        found[option] = paths[0]
    digest = hashlib.sha256()
    with found['raw'].open('rb') as stream:
        while block := stream.read(1 << 24):
            digest.update(block)
    if digest.hexdigest() != RAW_SHA256:
        raise SystemExit(f'원본 CSV가 다름: {found["raw"]}')
    return found


def gpu_count():
    try:
        listed = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return 0
    return len([line for line in listed.splitlines() if line.startswith('GPU')])


def start(base, extra, log, gpu=None):
    env = dict(os.environ)
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    stream = log.open('a', encoding='utf-8', buffering=1)
    return subprocess.Popen([*base, *extra], cwd=HERE, env=env, stdout=stream, stderr=subprocess.STDOUT)


def train(base, args, deadline):
    """빈 GPU에 다음 시드를 맡긴다. 시간이 다 되면 저장된 상태에서 멈춘다."""
    slots = max(1, gpu_count())
    waiting, running, failed = list(args.seeds), {}, []
    while waiting or running:
        for gpu in range(slots):
            if gpu not in running and waiting:
                seed = waiting.pop(0)
                log = args.output / f'train_seed{seed}.log'
                running[gpu] = (seed, start(base, [*CURVES, '--seeds', str(seed), '--models', *args.models], log, gpu))
                print(f'[{time.strftime("%H:%M:%S")}] 시드 {seed} 시작 (GPU {gpu}, 로그 {log.name})', flush=True)
        time.sleep(20)
        for gpu, (seed, process) in list(running.items()):
            if process.poll() is not None:
                print(f'[{time.strftime("%H:%M:%S")}] 시드 {seed} {"완료" if process.returncode == 0 else "실패"}', flush=True)
                failed += [seed] if process.returncode else []
                del running[gpu]
        if time.monotonic() > deadline and running:
            print('시간 제한. 저장된 곳까지 두고 멈춤. 다시 실행하면 이어서 함', flush=True)
            for _, process in running.values():
                process.terminate()
                process.wait()
            return failed, False
    return failed, not failed


def report(args):
    """끝난 모델을 세고, 전달에 필요한 파일만 묶는다."""
    rows = []
    for seed in args.seeds:
        for model in args.models:
            folders = sorted(args.output.glob(f'runs/*/seed_{seed}/{model}'))
            folder = folders[-1] if folders else None
            done = folder is not None and (folder / 'results.csv').is_file()
            record = json.loads((folder / 'training.json').read_text(encoding='utf-8')) if done else {}
            rows.append({'seed': seed, 'model': model, 'done': done,
                         'best': record.get('best_epoch', record.get('best_tree')),
                         'validation_mean_ap': (record.get('key') or [None])[0],
                         'minutes': round(record.get('seconds', 0) / 60, 1)})
    with (args.output / 'status.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row, flush=True)
    target = args.output / f'paper_split_seeds_{"_".join(map(str, args.seeds))}.zip'
    with ZipFile(target, 'w', ZIP_DEFLATED) as archive:
        for path in sorted(args.output.rglob('*')):
            inside = path.relative_to(args.output)
            if path.is_file() and path.suffix in DELIVER and not set(SKIP) & set(inside.parts):
                archive.write(path, inside)
    print(f'전달할 파일: {target} ({target.stat().st_size / 1e6:.1f} MB)', flush=True)
    return all(row['done'] for row in rows)


def main():
    args = parse()
    deadline = time.monotonic() + args.hours * 3600
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.resume_from:
        print(f'앞선 실행을 가져옴: {args.resume_from}', flush=True)
        shutil.copytree(args.resume_from, args.output, dirs_exist_ok=True)
    inputs = find_inputs(args.inputs)
    base = [sys.executable, '-u', '-m', 'whiteeye_all_bank.run', '--output', str(args.output), '--local', str(args.work),
            *BUDGET, *(value for option, path in inputs.items() for value in (f'--{option}', str(path.resolve())))]
    prepare = start(base, ['--prepare-only'], args.output / 'prepare.log')
    print('입력 특성을 준비함(이미 있으면 바로 넘어감)', flush=True)
    if prepare.wait():
        raise SystemExit((args.output / 'prepare.log').read_text(encoding='utf-8')[-3000:])
    manifest = sorted((args.output / 'cache').glob('*/manifest.json'))[-1]
    shutil.copyfile(manifest, args.output / 'data_manifest.json')
    print('입력 확인:', json.loads(manifest.read_text(encoding='utf-8'))['audit'], flush=True)
    failed, finished = train(base, args, deadline)
    complete = report(args)
    for seed in failed:
        print(f'시드 {seed} 로그 끝부분:\n' + (args.output / f'train_seed{seed}.log').read_text(encoding='utf-8')[-3000:], flush=True)
    if failed:
        raise SystemExit(1)
    print('모두 끝남' if finished and complete else '아직 남은 모델이 있음. 같은 명령을 다시 실행', flush=True)


if __name__ == '__main__':
    main()
