"""실험 식별, 중간 파일 쓰기 및 체크포인트 복구."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def identity(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.partial')
    try:
        writer(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, value):
    atomic(path, lambda p: p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                                       encoding='utf-8'))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


class Progress:
    """두 슬롯 중 마지막으로 정상 저장된 상태를 불러온다."""

    def __init__(self, folder, extension, load, dump):
        self.paths = [folder / f'progress_{i}.{extension}' for i in range(2)]
        self.load, self.dump = load, dump
        self.generation = -1

    def restore(self):
        readable = []
        for path in self.paths:
            if path.is_file():
                try:
                    payload = self.load(path)
                    if not isinstance(payload.get('generation'), int):
                        raise ValueError('저장 세대 번호가 없습니다.')
                    readable.append(payload)
                except Exception as exc:
                    print(f'체크포인트 읽기 실패: {path.name} ({exc})', flush=True)
        if not readable:
            if any(path.exists() for path in self.paths):
                raise RuntimeError('저장 슬롯 두 개를 확인했지만 읽을 수 있는 체크포인트가 없습니다.')
            return None
        state = max(readable, key=lambda item: item['generation'])
        self.generation = state.pop('generation')
        return state

    def save(self, state):
        revision = self.generation + 1
        atomic(self.paths[revision % 2], lambda path: self.dump(path, {**state, 'generation': revision}))
        self.generation = revision


def torch_progress(folder):
    import torch

    return Progress(folder, 'pt', lambda p: torch.load(p, map_location='cpu', weights_only=True),
                    lambda p, state: torch.save(state, p))


def source_version():
    return {p.name: checksum(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
