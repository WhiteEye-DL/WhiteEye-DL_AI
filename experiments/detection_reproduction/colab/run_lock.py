"""실행마다 고유한 run ID와 폴더를 주고, 같은 폴더에 두 런타임이 함께 쓰지 못하게 막는다(12/14 시드 44에서 생긴 일).

claim(base)     : base/run_<ID>/ 를 새로 만들거나, 멈춰 있는 실행이 있으면 그 폴더를 이어받는다.
                  다른 기계가 아직 쓰고 있으면(심장박동이 STALE초 안) 멈춘다.
guard.check()   : 쓰기 직전에 부른다. 그 사이 다른 실행이 주인이 됐으면 더 쓰지 않고 멈춘다.
주인 표시는 OWNER.json, 이어받은 기록은 runs.jsonl 에 남는다.
Drive는 기계 사이에 늦게 맞춰지므로(보통 수 초~1분) 처음 잡을 때 SETTLE초 기다렸다가 한 번 더 확인한다.
"""
import json
import os
import socket
import threading
import time
from pathlib import Path
from uuid import uuid4

BEAT, STALE, SETTLE = 60, 900, 45


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def write(path, value):
    temp = path.with_name(f'.{path.name}.{uuid4().hex[:8]}')
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def alive(owner):
    """같은 기계면 프로세스가 살아 있는지 보고, 다른 기계면 심장박동으로 판단한다."""
    if not owner or owner.get('done'):
        return False
    if owner['host'] == socket.gethostname():
        try:
            return 'python' in Path(f'/proc/{owner["pid"]}/cmdline').read_text()
        except OSError:
            return False
    return time.time() - owner['beat'] < STALE


class Guard:
    def __init__(self, folder, run_id, settle=SETTLE):
        self.folder, self.run_id, self.file, self.lost = folder, run_id, folder / 'OWNER.json', False
        self.me = {'run_id': run_id, 'session': uuid4().hex[:8], 'host': socket.gethostname(), 'pid': os.getpid(), 'start': time.strftime('%F %T')}
        self.beat()
        with open(folder / 'runs.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(self.me, ensure_ascii=False) + '\n')
        time.sleep(settle)
        self.check()
        threading.Thread(target=self.loop, daemon=True).start()

    def beat(self, **more):
        write(self.file, {**self.me, 'beat': time.time(), **more})

    def check(self):
        now = read(self.file)
        if self.lost or (now and now['session'] != self.me['session']):
            self.lost = True
            raise SystemExit(f'중복 실행: {self.folder} 의 주인이 바뀜. 더 쓰지 않고 멈춤')

    def loop(self):
        while True:
            time.sleep(BEAT)
            now = read(self.file)
            if now and now['session'] != self.me['session']:
                self.lost = True
                return
            if now and now.get('done'):
                return
            self.beat()

    def finish(self):
        self.check()
        self.beat(done=True)


def claim(base, settle=SETTLE):
    """base 바로 아래에 이미 결과가 있으면(잠금을 넣기 전 실행) 그 폴더를 그대로 쓴다."""
    base.mkdir(parents=True, exist_ok=True)
    old = [base] if (base / 'config.json').is_file() else sorted(base.glob('run_*'), key=lambda p: p.stat().st_mtime)
    for folder in reversed(old):
        owner = read(folder / 'OWNER.json')
        if alive(owner):
            raise SystemExit(f'이미 실행 중: {folder} (기계 {owner["host"]}, 시작 {owner["start"]}). 새로 시작하지 않음')
    folder = old[-1] if old else base / f'run_{time.strftime("%m%d_%H%M", time.gmtime(time.time() + 32400))}_{uuid4().hex[:6]}'
    folder.mkdir(exist_ok=True)
    return folder, Guard(folder, folder.name if folder != base else base.name + '_flat', settle)
