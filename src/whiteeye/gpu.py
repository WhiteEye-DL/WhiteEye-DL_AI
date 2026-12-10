"""Colab · Kaggle(T4) 실행 보조 — 환경 판별, 버전 확인, GPU 메모리 · 시간 측정, OOM 복구, 결과 내보내기.

CPU 에서도 그대로 동작한다(측정값의 gpu 항목만 None). GPU 결과라고 적으려면 report()['device'] 가 cuda 여야 한다.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path


def detect_platform() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.path.exists("/content"):
        return "colab"
    return "local"


def default_roots(plat: str | None = None) -> dict:
    """플랫폼별 기본 경로 제안(환경변수로 덮어쓰기 가능). Drive/Kaggle 입력은 사용자가 준비."""
    plat = plat or detect_platform()
    if plat == "colab":
        return {"source": "/content/drive/MyDrive/WhiteEye/data", "work": "/content/work",
                "outputs": "/content/drive/MyDrive/WhiteEye/outputs"}
    if plat == "kaggle":
        return {"source": "/kaggle/input/whiteeye-data", "work": "/kaggle/working/work", "outputs": "/kaggle/working/outputs"}
    return {}


def gpu_info() -> dict:
    out = {"platform": detect_platform(), "python": platform.python_version()}
    try:
        import torch
        out["torch"] = torch.__version__
        out["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            out.update(gpu_name=p.name, gpu_total_mb=round(p.total_memory / 2**20), cuda=torch.version.cuda,
                       capability=f"{p.major}.{p.minor}")
    except ImportError:
        out["torch"] = None
    if shutil.which("nvidia-smi"):
        try:
            out["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                                "--format=csv,noheader"], capture_output=True, text=True,
                                               timeout=20).stdout.strip()
        except Exception as e:  # noqa: BLE001
            out["nvidia_smi"] = f"error: {e}"
    return out


def check_versions(req_file: str | Path) -> list[dict]:
    """requirements 파일의 'pkg==ver' 와 설치 버전 비교. 반환: 불일치 목록(빈 목록이면 모두 일치)."""
    bad = []
    for line in Path(req_file).read_text("utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" not in line:
            continue
        pkg, want = [x.strip() for x in line.split("==")]
        try:
            have = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            have = None
        if have != want:
            bad.append({"package": pkg, "want": want, "have": have})
    return bad


@contextmanager
def measure(label: str, store: dict):
    """경과 시간 · GPU 최대 메모리(MB) · RSS 기록."""
    import psutil
    try:
        import torch
        cuda = torch.cuda.is_available()
    except ImportError:
        cuda = False
    if cuda:
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    yield
    if cuda:
        torch.cuda.synchronize()
    store[label] = {"sec": round(time.perf_counter() - t0, 3),
                    "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
                    "rss_mb": round(psutil.Process().memory_info().rss / 2**20, 1),
                    "device": "cuda" if cuda else "cpu"}


def run_with_oom_retry(fn, batch_size: int, min_batch: int = 256, log=print):
    """fn(batch_size) 실행 중 CUDA OOM 이면 캐시를 비우고 배치를 절반으로 줄여 재시도."""
    import torch
    bs = batch_size
    while True:
        try:
            return fn(bs), bs
        except RuntimeError as e:  # torch.cuda.OutOfMemoryError 는 RuntimeError 하위
            if "out of memory" not in str(e).lower() or bs // 2 < min_batch:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            bs //= 2
            log(f"OOM → batch_size {bs} 로 재시도")


def export_results(obj: dict, out_dir: str | Path, name: str) -> Path:
    """결과 JSON 을 원자적으로 저장(Drive 동기화 중 끊겨도 반쯤 쓴 파일이 남지 않게)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fp = out / f"{name}.json"
    tmp = fp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), "utf-8")
    tmp.replace(fp)
    return fp
