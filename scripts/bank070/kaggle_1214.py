"""Kaggle 에서 12/14 대기열을 돌리는 순서 — 원본 확인 → 은행별 입력 만들기 → 환경 기록 → 짧은 확인 → 플랫폼 비교 → GPU 별 대기열.

  python -u scripts/bank070/kaggle_1214.py <단계> [...]      단계: raw · build · env · restore · smoke · platform · run · pack
- 공개 원본 CSV 하나만 쓴다. 기대값(SHA-256 · 행 수 · data_version · 날짜별 건수)은 configs/kaggle_1214.yaml 에 있고 다르면 멈춘다.
- 경로는 환경변수로 바꾼다: WK_INPUT(/kaggle/input) · WK_WORK(/kaggle/temp/wk) · WK_OUT(/kaggle/working).
- 실행 중 결과는 WK_WORK/L02_kaggle 에 쌓고, 15분마다와 끝날 때 WK_OUT/L02_kaggle.zip 으로 묶는다(Kaggle 출력은 파일 수 제한이 있음).
- 이전 버전의 출력을 입력으로 붙이면 restore 가 그 zip 을 풀어 이어 간다. 끝난 실행은 건너뛴다.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import platform as pf
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.utils import sha256_file  # noqa: E402

TRANS = "HI-Small_Trans.csv"
HERE = ROOT / "scripts/bank070"


def where():
    inp, work, out = (Path(os.environ.get(k, v)) for k, v in (("WK_INPUT", "/kaggle/input"), ("WK_WORK", "/kaggle/temp/wk"), ("WK_OUT", "/kaggle/working")))
    live = work / "L02_kaggle"
    live.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    return inp, work, out, live


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(p)


def run(cmd, env=None, **k):
    return subprocess.run([sys.executable, "-u", *map(str, cmd)], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8", **(env or {})}, **k)


# ---------------------------------------------------------------------------- 원본 · 입력
def count_ids(path, banks):
    """polars 를 쓰지 않고 원본 글자 그대로 센다: 행 수, 은행 문자열별 · 날짜별 (거래, 양성). 은행 ID 가 정수로 읽히는 문제(AI #12)를 잡는 기준값."""
    n, c = 0, {b: collections.defaultdict(lambda: [0, 0]) for b in banks}
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        head = next(r)
        for x in r:
            n += 1
            for b in {x[1], x[3]} & c.keys():
                k = c[b][int(x[0][8:10]) - 1]
                k[0] += 1
                k[1] += int(x[10])
    return n, head, {b: {str(d): v for d, v in sorted(k.items())} for b, k in c.items()}


def raw(cfg):
    inp, work, _, live = where()
    hit = sorted(inp.rglob(TRANS))
    if len(hit) != 1:
        raise SystemExit(f"{inp} 아래 {TRANS} 가 {len(hit)}개. 데이터셋 {cfg['dataset']} 을 입력에 붙였는지 확인")
    sha = sha256_file(hit[0])
    if sha != cfg["raw_sha256"]:
        raise SystemExit(f"원본이 다름: {sha}")
    n, head, ids = count_ids(hit[0], [*cfg["banks"], "0012", "12", "1"])
    if n != cfg["rows"] or head != cfg["header"]:
        raise SystemExit(f"행 수 {n:,} 또는 열 {head} 이 다름")
    # 같은 폴더의 HI-Small_accounts.csv 가 들어가면 data_version 이 달라지므로 거래 파일 하나만 든 폴더를 만든다
    only = work / "raw"
    only.mkdir(parents=True, exist_ok=True)
    if not (only / TRANS).exists():
        (only / TRANS).symlink_to(hit[0])
    if [p.name for p in only.iterdir()] != [TRANS]:
        raise SystemExit(f"{only} 에 다른 파일이 있음")
    save(live / "raw_check.json", {"path": str(hit[0]), "sha256": sha, "rows": n, "header": head, "by_bank_day": ids})
    print(f"원본 확인: {n:,}행, SHA-256 일치. 문자열로 센 전체 거래 {({b: sum(v[0] for v in k.values()) for b, k in ids.items()})}", flush=True)


def build(cfg):
    import polars as pl
    _, work, _, live = where()
    ids = json.loads((live / "raw_check.json").read_text("utf-8"))["by_bank_day"]
    for b, want in cfg["banks"].items():
        d = work / f"wk1212_{b}A"
        if not (d / "manifest.json").exists():
            if run([HERE / "build_070a.py", "--bank", b, "--raw", work / "raw", "--out", d]).returncode:
                raise SystemExit(f"{b}: 입력을 만들지 못함")
        m = json.loads((d / "manifest.json").read_text("utf-8"))
        if m["data_version"] != want["data_version"]:
            raise SystemExit(f"{b}: data_version {m['data_version']} ≠ {want['data_version']} (raw {list(m['raw_sha256'])}). 결과를 Colab 과 나란히 볼 수 없으므로 멈춤")
        seen = {str(k): v for k, v in ids[b].items() if int(k) <= 7}
        if m["counts"]["daily"] != seen:
            raise SystemExit(f"{b}: 날짜별 건수가 원본 문자열로 센 값과 다름(은행 ID 형 변환 의심)\n {m['counts']['daily']}\n {seen}")
        f = pl.read_parquet(d / "features.parquet", columns=["from_bank", "to_bank"])
        if f.dtypes != [pl.String, pl.String] or not f.select(((pl.col("from_bank") == b) | (pl.col("to_bank") == b)).all()).item():
            raise SystemExit(f"{b}: 은행 ID 가 문자열이 아니거나 다른 은행 거래가 섞임")
        same = m["content_hash_no_amount"] == want["content_hash"]
        save(live / f"data_{b}.json", {k: m[k] for k in ("data_version", "content_hash_no_amount", "counts", "raw_sha256", "code_sha256", "polars")} | {"content_hash_matches": same})
        print(f"{b}: {m['data_version']} 일치, 은행 문자열 · 날짜별 건수 일치, 값 해시 {'일치' if same else '다름(끝자리 차이일 수 있음. platform 단계의 값을 확인)'}", flush=True)


def env(cfg):
    import torch
    _, _, _, live = where()
    pk = {}
    for k in ("torch", "torch_geometric", "lightgbm", "polars", "numpy", "scipy", "scikit-learn", "pyarrow"):
        try:
            pk[k] = version(k)
        except PackageNotFoundError:
            pk[k] = None
    gpu = []
    for i in range(torch.cuda.device_count()):
        x = torch.randn(512, 512, device=f"cuda:{i}")          # 이름만 보이고 연산이 안 되는 GPU(지원이 끝난 세대)를 여기서 걸러 낸다
        (x @ x).sum().item()
        gpu.append(torch.cuda.get_device_name(i))
    r = {"python": pf.python_version(), "packages": pk, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "gpu": gpu, "cpu": os.cpu_count(),
         "commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
         "platform": "kaggle" if Path("/kaggle").exists() else pf.platform()}
    save(live / "platform.json", r)
    print(json.dumps(r, ensure_ascii=False, indent=1), flush=True)
    if not gpu and not cfg.get("allow_cpu"):
        raise SystemExit("GPU 가 없음. Accelerator 를 GPU T4 x2 로 바꾼다")


# ---------------------------------------------------------------------------- 이어 하기 · 묶기
def clean(live):
    """중간에 끊겨 반쯤 쓰인 결과를 지운다(다시 실행된다)."""
    bad = 0
    for p in live.rglob("s*_d*.json"):
        try:
            json.loads(p.read_text("utf-8"))
            ok = p.with_suffix(".parquet").stat().st_size > 0
        except (ValueError, OSError):
            ok = False
        if not ok:
            p.unlink()
            bad += 1
    return bad


def restore(cfg):
    inp, _, _, live = where()
    n = 0
    for z in sorted(inp.rglob("L02_kaggle.zip")):
        with ZipFile(z) as f:
            for i in f.infolist():
                to = live / i.filename
                if not i.is_dir() and not to.exists() and live.resolve() in to.resolve().parents:
                    f.extract(i, live)
                    n += 1
    print(f"이전 출력에서 {n}개 파일을 가져옴, 깨진 결과 {clean(live)}개 지움, 끝난 실행 {len(list(live.glob('HI-Small-*/*/s*_d*.json')))}개", flush=True)


def pack(cfg=None):
    _, _, out, live = where()
    tmp = out / "L02_kaggle.tmp"
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for p in sorted(live.rglob("*")):
            if p.is_file() and p.suffix != ".tmp":
                z.write(p, p.relative_to(live).as_posix())
    tmp.replace(out / "L02_kaggle.zip")


# ---------------------------------------------------------------------------- 실행
def gpus():
    import torch
    return list(range(torch.cuda.device_count())) or [""]


def threads():
    return {k: str(max(1, (os.cpu_count() or 2) // max(1, len(gpus())))) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS")}


def smoke(cfg):
    """GPU 마다 LightGBM · GINE · 이웃 모델을 30회씩. 결과는 본 결과와 다른 폴더에 둔다."""
    _, work, _, _ = where()
    d = [work / f"wk1212_{b}A" for b in cfg["banks"]]
    for g in gpus():
        r = run([HERE / "run_lab.py", "--data", *d, "--out", work / f"smoke_g{g}", "--groups", "shift", "graph_nw", "--only", "lgbm_noweek", "x8_gine_noweek", "w2_minute", "--seeds", 42, "--folds", 5,
                 "--set", "steps=30", "n_eval=3", *cfg.get("extra", [])], {"CUDA_VISIBLE_DEVICES": str(g)}, capture_output=True, text=True, encoding="utf-8")
        print(f"GPU {g}: " + ("통과" if r.returncode == 0 else r.stdout[-1500:] + r.stderr[-1500:]), flush=True)
        if r.returncode:
            raise SystemExit("짧은 확인 실패")


def platform(cfg):
    """Colab 에서 끝난 E13 실행 하나(012 · 시드 42 · 9/6 · 무증강)를 GPU 마다 한 번씩 다시 돌려 값을 비교한다. 결과는 본 결과와 섞지 않는다."""
    _, work, _, live = where()
    data = work / "wk1212_012A"
    v = json.loads((data / "manifest.json").read_text("utf-8"))["data_version"]
    root, t = live / "platform_check", time.time()
    ps = {g: subprocess.Popen([sys.executable, "-u", str(HERE / "run_lab_aug.py"), "--data", str(data), "--out", str(root / f"g{g}"), "--methods", "none", "--seeds", "42", "--folds", "5",
                               *cfg.get("extra_aug", [])], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                              env={**os.environ, **threads(), "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8", "CUDA_VISIBLE_DEVICES": str(g)}) for g in gpus()}
    if any([p.wait() for p in ps.values()]):
        raise SystemExit("플랫폼 확인 실행 실패")
    keys = ("ap", "encoder_ap", "ap_best", "best_step", "train_ap")
    got = {f"g{g}": {k: json.loads((root / f"g{g}" / v / "aug_none/s42_d5.json").read_text("utf-8"))[k] for k in keys} for g in ps}
    ref = cfg.get("colab_aug_none_s42_d5") or {}
    spread = max(x["ap"] for x in got.values()) - min(x["ap"] for x in got.values())
    out = {"kaggle": got, "colab": ref, "kaggle_spread": spread, "minutes": round((time.time() - t) / 60, 1)}
    if ref.get("ap") is not None:
        out["diff"] = float(sum(x["ap"] for x in got.values()) / len(got) - ref["ap"])
        out["limit"] = max(0.02, 2 * spread)
        out["same"] = abs(out["diff"]) <= out["limit"]
    save(live / "platform_check.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    print("Colab 값이 없어 비교하지 못함. configs/kaggle_1214.yaml 또는 WK_COLAB_AP 로 넣는다" if "diff" not in out else
          f"차이 {out['diff']:+.4f}, 허용 {out['limit']:.4f} → " + ("같은 수준" if out["same"] else "다름. 두 플랫폼의 AP 를 나란히 비교하지 않는다(한 실험 안의 비교는 그대로 가능)"), flush=True)


def stop(p):
    import psutil
    try:
        tree = [*psutil.Process(p.pid).children(recursive=True), psutil.Process(p.pid)]
    except psutil.NoSuchProcess:
        return
    for q in tree:
        try:
            q.terminate()
        except psutil.NoSuchProcess:
            pass
    for q in psutil.wait_procs(tree, 20)[1]:
        q.kill()


def queues(cfg, hours, only, poll=30, show=600, every=900):
    """은행마다 대기열 하나, GPU 마다 프로세스 하나. 시간이 다 되면 멈추고 묶는다(다음 세션에서 이어 감)."""
    _, work, _, live = where()
    wait = [q for q in cfg["queues"] if not only or q["tag"] in only]
    free, on, done = gpus(), {}, {}
    t0 = last = packed = time.time()
    while wait or on:
        while wait and free:
            q, g = wait.pop(0), free.pop(0)
            cmd = [sys.executable, "-u", str(HERE / "queue_lab.py"), "--queue", str(ROOT / q["file"]), "--tag", q["tag"], "--data", str(work / f"wk1212_{q['bank']}A"), "--out", str(live), *cfg.get("extra_queue", [])]
            log = open(live / f"queue{q['tag']}.txt", "a", encoding="utf-8")
            on[q["tag"]] = (subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **threads(), "CUDA_VISIBLE_DEVICES": str(g), "PYTHONIOENCODING": "utf-8"}), g, log)
            print(f"[{time.strftime('%H:%M:%S')}] {q['tag']} → GPU {g}", flush=True)
        time.sleep(poll)
        for tag, (p, g, log) in list(on.items()):
            if p.poll() is not None:
                done[tag] = "완료" if p.returncode == 0 else f"실패 있음({p.returncode})"
                print(f"[{time.strftime('%H:%M:%S')}] {tag} {done[tag]}", flush=True)
                log.close()
                free.append(g)
                del on[tag]
        now = time.time()
        if now - last >= show:
            last = now
            for f in sorted(live.glob("status_1214*.json")):
                s = json.loads(f.read_text("utf-8"))
                print(f"[{time.strftime('%H:%M:%S')}] {f.stem[11:]} {s['current']}: " + " · ".join(f"{r['step']} {r['done']}/{r['total']}" for r in s["steps"] if r["total"]), flush=True)
        if now - packed >= every:
            packed = now
            pack()
        if now - t0 >= hours * 3600 and (wait or on):
            for tag, (p, _, log) in on.items():
                stop(p)
                log.close()
                done[tag] = "시간이 되어 멈춤"
            done |= {q["tag"]: "시작 못 함" for q in wait}
            break
    bad = clean(live)
    save(live / "session.json", {"hours": round((time.time() - t0) / 3600, 2), "queues": done, "removed_partial": bad, "ended": time.strftime("%Y-%m-%d %H:%M:%S")})
    pack()
    ok = all(v == "완료" for v in done.values())
    print(f"{done}, 반쯤 쓰인 결과 {bad}개 지움. 결과: L02_kaggle.zip. " + ("KAGGLE_1214_DONE" if ok else "KAGGLE_1214_PARTIAL: 이 버전의 출력을 입력으로 붙여 다시 실행하면 이어 간다"), flush=True)
    return ok


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stages", nargs="+", choices=("raw", "build", "env", "restore", "smoke", "platform", "run", "pack"))
    p.add_argument("--config", type=Path, default=ROOT / "configs/kaggle_1214.yaml")
    p.add_argument("--hours", type=float, help="run 단계의 시간 상한. 기본은 설정 파일")
    p.add_argument("--only", nargs="*", help="run 단계에서 돌릴 대기열 이름(_012 · _001)")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load(a.config.read_text("utf-8"))
    if os.environ.get("WK_COLAB_AP"):
        cfg["colab_aug_none_s42_d5"] = {"ap": float(os.environ["WK_COLAB_AP"])}
    for s in a.stages:
        print(f"=== {s}", flush=True)
        queues(cfg, a.hours or cfg["hours"], a.only, **cfg.get("timing", {})) if s == "run" else globals()[s](cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
