"""공통 유틸리티: 설정 로딩, 경로, 시드 고정, 해시, 시간·메모리 측정.

경로 우선순위 (로컬 · Colab · Kaggle 이 같은 코드를 쓰도록)
  1) 환경변수  WHITEEYE_SOURCE_ROOT / WHITEEYE_WORK_ROOT / WHITEEYE_OUTPUT_ROOT
  2) configs/paths.local.yaml  (Git 제외, 개인 PC 경로)
  3) configs/data.yaml 의 roots 기본값 (저장소 안 data/ · outputs/)

source 루트(raw · interim · processed)는 **읽기 전용**으로만 쓴다. 새로 만드는 파일은 work/outputs 루트에 쓴다.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / "configs"


def load_yaml(fp: str | Path) -> dict:
    with open(fp, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(name: str = "data") -> dict:
    cfg = load_yaml(CONFIG_DIR / f"{name}.yaml")
    local = CONFIG_DIR / "paths.local.yaml"
    if name == "data" and local.exists():
        over = load_yaml(local)
        cfg.setdefault("roots", {}).update(over.get("roots", {}))
    return cfg


def _abs(p: str | Path) -> Path:
    p = Path(os.path.expandvars(os.path.expanduser(str(p))))
    return p if p.is_absolute() else REPO / p


def root_dir(name: str, cfg: dict | None = None) -> Path:
    """name ∈ {source, work, outputs}."""
    cfg = cfg or load_config("data")
    env = os.environ.get(f"WHITEEYE_{name.upper()}_ROOT")
    if name == "outputs":  # 문서 · 노트북의 표기(WHITEEYE_OUTPUT_ROOT)를 우선, 복수형도 허용
        env = os.environ.get("WHITEEYE_OUTPUT_ROOT") or env
    return _abs(env or cfg["roots"][name])


def data_path(key: str, cfg: dict | None = None) -> Path:
    """configs/data.yaml 의 paths.<key> = {root, sub} → 절대 경로."""
    cfg = cfg or load_config("data")
    spec = cfg["paths"][key]
    return root_dir(spec["root"], cfg) / spec["sub"]


def processed_dir(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config("data")
    return data_path("processed", cfg) / cfg["dataset"]


def env_dir(env: str = "A", cfg: dict | None = None) -> Path:
    return processed_dir(cfg) / f"env_{env}"


def work_dir(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config("data")
    p = data_path("derived", cfg) / cfg["dataset"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    import numpy as np
    np.random.seed(seed)
    import sys
    if "torch" in sys.modules:
        t = sys.modules["torch"]
        t.manual_seed(seed)
        if t.cuda.is_available():
            t.cuda.manual_seed_all(seed)


def sha256_file(fp: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sha256_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def rss_mb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 2**20


def free_ram_gb() -> float:
    import psutil
    return psutil.virtual_memory().available / 2**30


def free_disk_gb(p: Path) -> float:
    import shutil
    p = Path(p)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 2**30


def check_resources(min_ram_gb: float, min_disk_gb: float, path: Path) -> dict:
    """대용량 작업 전 자원 확인. 부족하면 RuntimeError (WHITEEYE_SKIP_RESOURCE_CHECK=1 로만 우회)."""
    st = {"free_ram_gb": round(free_ram_gb(), 2), "free_disk_gb": round(free_disk_gb(path), 2)}
    short = []
    if st["free_ram_gb"] < min_ram_gb:
        short.append(f"RAM {st['free_ram_gb']}GB < {min_ram_gb}GB")
    if st["free_disk_gb"] < min_disk_gb:
        short.append(f"disk {st['free_disk_gb']}GB < {min_disk_gb}GB")
    if short and os.environ.get("WHITEEYE_SKIP_RESOURCE_CHECK") != "1":
        raise RuntimeError("자원 부족으로 시작하지 않음: " + "; ".join(short))
    return st


@contextmanager
def timer(label: str, store: dict | None = None, quiet: bool = False):
    t0, m0 = time.perf_counter(), rss_mb()
    yield
    dt, m1 = time.perf_counter() - t0, rss_mb()
    if not quiet:
        print(f"[{label}] {dt:.1f}s, RSS {m0:.0f}->{m1:.0f} MB", flush=True)
    if store is not None:
        store[label] = {"seconds": round(dt, 3), "rss_mb_after": round(m1, 1)}


def save_json(obj, fp: Path) -> None:
    fp = Path(fp)
    fp.parent.mkdir(parents=True, exist_ok=True)
    tmp = fp.with_suffix(fp.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)
    tmp.replace(fp)


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
