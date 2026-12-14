"""12/14 실험 대기열 실행기 — configs/queue_1214.yaml 의 단계를 위에서부터 하나씩 실행한다.

  python -u scripts/bank070/queue_lab.py --data <wk1212_012A> --out <L01_lab> [--steps 이름 ...]   실행(끊기면 같은 명령을 다시)
  python scripts/bank070/queue_lab.py --data ... --out ... --status [--watch 60]                    상태만 출력
- 단계 하나가 실패해도 다음 단계로 넘어간다. 끝난 조건을 건너뛰는 일은 run_lab.py · run_lab_aug.py 가 한다.
- 상태: <out>/status_1214.json (1분마다 갱신), 로그: <out>/log_1214_<단계>.txt
- needs 에 적은 단계가 실패하면 그 단계는 건너뛴다(스모크 → 본 실행).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SEEDS, FOLDS = (42, 43, 44, 45, 46), (3, 4, 5)


def picked(args, flag, default):
    """args 에서 flag 뒤의 정수 목록."""
    if flag not in args:
        return default
    v = []
    for x in args[args.index(flag) + 1:]:
        if str(x).startswith("--"):
            break
        v.append(int(x))
    return tuple(v)


def progress(st, root):
    """(끝난 수, 전체 수, 끝난 실행의 평균 초)"""
    if "{tmp}" in " ".join(map(str, st["args"])):
        return 0, 0, None
    fs = [root / n / f"s{s}_d{d}.json" for n in st["runs"] for s in picked(st["args"], "--seeds", SEEDS) for d in picked(st["args"], "--folds", FOLDS)]
    done = [f for f in fs if f.exists()]
    sec = []
    for f in done[-5:] + done[:5]:
        try:
            r = json.loads(f.read_text("utf-8"))
            sec.append(r["sec"] + (r.get("gan_sec", 0) + r.get("enc_sec", 0)) / len(st["runs"]))      # 인코더 · GAN 은 방법들이 나눠 쓴다
        except (ValueError, KeyError, OSError):      # 쓰는 중인 파일
            pass
    return len(done), len(fs), (round(sum(sec) / len(sec), 1) if sec else None)


def tail(p):
    try:
        return p.read_text("utf-8", errors="replace").strip().splitlines()[-1][:160]
    except (OSError, IndexError):
        return ""


def snapshot(steps, info, root, out, current, t0):
    rows = []
    for st in steps:
        d, n, sec = progress(st, root)
        rows.append({"step": st["name"], "state": info.get(st["name"], {}).get("state", "대기"), "done": d, "total": n, "sec_per_run": sec,
                     "left_min": None if sec is None else round((n - d) * sec / 60, 1), **{k: v for k, v in info.get(st["name"], {}).items() if k != "state"},
                     "last": tail(out / f"log_1214_{st['name']}.txt")})
    return {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(), "current": current, "elapsed_min": round((time.time() - t0) / 60, 1), "steps": rows}


def save(p, s):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(p)


def show(s):
    print(f"{s['updated']} 갱신 · 지금 {s['current'] or '없음'} · 실행 {s['elapsed_min']}분")
    for r in s["steps"]:
        print(f"  {r['step']:<18} {r['state']:<4} {r['done']}/{r['total']}  실행당 {r['sec_per_run']}초  남은 예상 {r['left_min']}분  | {r['last']}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--queue", default=str(ROOT / "configs/queue_1214.yaml"))
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", nargs="*")
    p.add_argument("--tag", default="", help="대기열 두 개를 동시에 돌릴 때 상태 파일을 나누는 이름(단계가 겹치지 않게 --steps 로 나눈다)")
    p.add_argument("--extra", nargs="*", default=[], help="모든 단계에 덧붙일 인자(시험용), 예: no-count-check")
    p.add_argument("--allow-cpu", action="store_true", help="시험용. 없으면 GPU 가 없을 때 시작하지 않는다")
    p.add_argument("--status", action="store_true")
    p.add_argument("--watch", type=int, help="--status 를 이 초마다 되풀이. 대기열이 끝나면 멈춘다")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out = Path(a.out)
    root = out / json.loads((Path(a.data) / "manifest.json").read_text("utf-8"))["data_version"]

    def plan():
        return [s for s in yaml.safe_load(Path(a.queue).read_text("utf-8"))["steps"] if not a.steps or s["name"] in a.steps]

    stat = out / f"status_1214{a.tag}.json"
    if a.status:
        while True:
            if stat.exists():
                s = json.loads(stat.read_text("utf-8"))
                show(s)
                if a.watch and s["current"] is None:
                    return 0
            else:
                show(snapshot(plan(), {}, root, out, None, time.time()))
            if not a.watch:
                return 0
            sys.stdout.flush()
            time.sleep(a.watch)
    if not a.allow_cpu:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("GPU 가 없음. 런타임 유형을 확인하세요(시험이면 --allow-cpu)")
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
    info, t0 = {}, time.time()
    while True:
        st = next((s for s in plan() if s["name"] not in info), None)        # 단계마다 계획을 다시 읽는다
        if st is None:
            break
        n = st["name"]
        if info.get(st.get("needs"), {}).get("state") in ("실패", "건너뜀"):
            info[n] = {"state": "건너뜀", "why": f"{st['needs']} 실패"}
            continue
        info[n] = {"state": "실행", "started": time.strftime("%H:%M:%S")}
        args = [str(x).replace("{tmp}", str(out / "smoke_1214")) for x in st["args"]]
        cmd = [sys.executable, "-u", str(ROOT / "scripts/bank070" / st["script"]), "--data", a.data, *([] if "--out" in args else ["--out", str(out)]), *args, *[f"--{x}" for x in a.extra]]
        print(f"[{time.strftime('%H:%M:%S')}] {n} 시작", flush=True)
        t = time.time()
        with open(out / f"log_1214_{n}.txt", "a", encoding="utf-8") as log:
            log.write(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
            log.flush()
            q = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            while True:
                save(stat, snapshot(plan(), info, root, out, n, t0))
                try:
                    rc = q.wait(60)
                    break
                except subprocess.TimeoutExpired:
                    pass
        info[n] |= {"state": "완료" if rc == 0 else "실패", "rc": rc, "minutes": round((time.time() - t) / 60, 1)}
        print(f"[{time.strftime('%H:%M:%S')}] {n} {info[n]['state']} {info[n]['minutes']}분", flush=True)
    s = snapshot(plan(), info, root, out, None, t0)
    save(stat, s)
    show(s)
    print("QUEUE_1214_DONE", flush=True)
    return int(any(v["state"] == "실패" for v in info.values()))


if __name__ == "__main__":
    raise SystemExit(main())
