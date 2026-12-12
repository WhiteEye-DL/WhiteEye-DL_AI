"""E13: 임베딩 증강 재비교 — 모든 방법의 헤드 갱신 횟수를 같게 하고 조기 멈춤 없이 비교한다.

  python scripts/bank070/run_lab_aug.py --data <wk1212_012A> --out <L01_lab> [--seeds ...] [--folds ...]
- 인코더: 기존 gine_full 과 같은 구조 · 학습 방식(전체 특성, 하루 전체 배치, Adam, 양성 가중치 = 음성/양성), 800회 고정.
  겹마다 그 겹의 학습일만 본다. 거래 임베딩 = 분류 헤드 첫 선형층 출력(학습일 통계로 표준화).
- 헤드: 기존 증강 헤드와 같은 구조 · 학습률 · 배치. 갱신 횟수만 고정. 인코더마다 헤드 시드 3개.
- 증강 재료는 학습일 양성 임베딩만 쓴다. mult 배만큼 만들어 학습에 더한다(weighted 는 같은 비중의 가중치).
결과 형식은 run_lab.py 와 같아 compare_lab.py · curve_lab.py 로 읽는다. ap = 헤드 시드 평균, 점수 파일 = 헤드 시드 평균 로짓.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.dl070 import augment as A  # noqa: E402
from whiteeye.dl070 import lab as L  # noqa: E402
from whiteeye.evaluate import ap_auc  # noqa: E402
from whiteeye.utils import sha256_obj  # noqa: E402

ENC = dict(head="gnn", opt="adam", batch=None, pos_weight="ratio", enc="gine", target="tx_hist_rel")
GAN = dict(noise=32, hidden=64, critic_steps=5, lr=2e-4, gp=10.0, batch=128)
METHODS = ("none", "weighted", "replicate", "interpolate", "gauss", "gan2k", "gan6k", "real_neg")


def head(d):
    return nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))


def make(method, P, N, mult, seed, gan):
    """(추가 표본, 양성 가중치)"""
    gen, n = torch.Generator().manual_seed(7000 + seed), len(P) * mult
    if method in ("none", "weighted"):
        return None, (1.0 + mult if method == "weighted" else 1.0)
    if method == "real_neg":            # 대조: 실제 음성에 양성 표시를 붙임. 라벨 수만 늘리는 효과
        return N[torch.randperm(len(N), generator=gen)[:n].to(N.device)], 1.0
    if method.startswith("gan"):
        return gan[int(method[3:-1]) * 1000], 1.0
    return getattr(A, {"gauss": "gaussian"}.get(method, method))(P, n, gen), 1.0


def fit_head(X, y, Xv, yv, pw, steps, every, seed):
    """갱신 횟수 고정. 반환: 검증 로짓 [평가 횟수, 행], AP 기록"""
    torch.manual_seed(seed)
    dev = X.device
    m = head(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-5)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev))
    S, hist, k = [], [], 0
    while k < steps:
        for b in torch.randperm(len(X), device=dev).split(4096):
            m.train()
            opt.zero_grad(set_to_none=True)
            bce(m(X[b]).squeeze(1), y[b]).backward()
            opt.step()
            k += 1
            if k % every == 0:
                m.eval()
                with torch.no_grad():
                    S.append(m(Xv).squeeze(1).double().cpu().numpy())
                hist.append({"step": k, "val_ap": ap_auc(yv, S[-1])["average_precision"]})
            if k >= steps:
                break
    return S, hist, m


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="*", default=[42, 43, 44, 45, 46])
    p.add_argument("--folds", type=int, nargs="*", default=[3, 4, 5])
    p.add_argument("--head-seeds", type=int, default=3)
    p.add_argument("--mult", type=int, default=9)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--enc-steps", type=int, default=800)
    p.add_argument("--gan-scale", type=float, default=1.0, help="시험용: GAN 횟수 배율")
    p.add_argument("--methods", nargs="*", default=list(METHODS))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    D = L.load(a.data)
    root, dev = Path(a.out) / D.data_version, a.device
    conf = {k: v for k, v in vars(a).items() if k in ("head_seeds", "mult", "steps", "every", "enc_steps", "gan_scale")}
    t00 = time.time()
    for s in a.seeds:
        for f in a.folds:
            fp = {m: root / f"aug_{m}" / f"s{s}_d{f}.json" for m in a.methods}
            sig = sha256_obj({"conf": conf, "enc": ENC, "gan": GAN, "seed": s, "day": f, "data": D.data_version})[:12]
            for m, q in fp.items():
                if q.exists() and json.loads(q.read_text("utf-8"))["signature"] != sig:
                    raise SystemExit(f"{q}: 다른 설정의 결과가 이미 있음")
            todo = [m for m, q in fp.items() if not q.exists()]
            if not todo:
                continue
            got = {}

            def hook(model, F, Xt):
                Z = torch.zeros(len(Xt), model.f[0].out_features, device=dev)
                with torch.no_grad():
                    for d in (*L.FOLDS[f], f):
                        i = torch.from_numpy(np.flatnonzero(D.day == d)).to(dev)
                        Z[i] = model.f[0](torch.cat([Xt[i], F.z(model, i, Xt[i], int(d))], 1))
                got["Z"] = Z

            r0, _, _ = L.run_fold(D, {**ENC, "steps": a.enc_steps}, f, s, dev, hook=hook)
            tr, va = np.flatnonzero(np.isin(D.day, L.FOLDS[f])), np.flatnonzero(D.day == f)
            Z = got["Z"]
            it = torch.from_numpy(tr).to(dev)
            Z = (Z - Z[it].mean(0)) / Z[it].std(0).clamp_min(1e-6)
            X, y, Xv, yv = Z[it], torch.from_numpy(D.y[tr].astype(np.float32)).to(dev), Z[torch.from_numpy(va).to(dev)], D.y[va]
            P, N = X[y == 1], X[y == 0]
            gan, tg = {}, time.time()
            if any(m.startswith("gan") for m in todo):
                at = {k: max(1, int(k * a.gan_scale)) for k in (2000, 6000)}
                snaps = {v: None for v in at.values()}
                torch.manual_seed(s)
                A.wgan_gp(P, len(P) * a.mult, torch.Generator().manual_seed(7000 + s), {**GAN, "steps": at[6000]}, log=lambda *_: None, snaps=snaps)
                gan = {k: snaps[v] for k, v in at.items()}
            tg = time.time() - tg
            for m in todo:
                t0 = time.time()
                new, pw = make(m, P, N, a.mult, s, gan)
                Xa, ya = (X, y) if new is None else (torch.cat([X, new]), torch.cat([y, torch.ones(len(new), device=dev)]))
                out, H, trap = [], [], []
                for h in range(a.head_seeds):
                    S, hist, net = fit_head(Xa, ya, Xv, yv, pw, a.steps, a.every, 100 * s + h)
                    keep = max(1, round(0.2 * len(S)))
                    out.append(np.mean(S[-keep:], 0))
                    H.append(hist)
                    with torch.no_grad():
                        trap.append(ap_auc(D.y[tr], net(X).squeeze(1).double().cpu().numpy())["average_precision"])
                aps = [ap_auc(yv, o)["average_precision"] for o in out]
                hist = [{"step": x[0]["step"], "val_ap": float(np.mean([z["val_ap"] for z in x]))} for x in zip(*H)]
                best = max(hist, key=lambda z: z["val_ap"])
                r = {"val_day": f, "seed": s, "n_pos_val": int(yv.sum()), "ap": float(np.mean(aps)), "ap_heads": aps, "ap_last": hist[-1]["val_ap"],
                     "ap_best": best["val_ap"], "best_step": best["step"], "train_ap": float(np.mean(trap)), "sec": round(time.time() - t0, 1),
                     "encoder_ap": r0["ap"], "gan_sec": round(tg, 1), "n_pos_train": len(P), "n_new": 0 if new is None else len(new), "pos_weight": pw,
                     "diagnostics": None if new is None else A.diagnostics(P, new), "group": "aug", "name": f"aug_{m}", "bank": D.bank,
                     "data_version": D.data_version, "signature": sig, "config": conf, "history": hist}
                fp[m].parent.mkdir(parents=True, exist_ok=True)
                pl.DataFrame({"tx_id": D.tx_id[va], "score": np.mean(out, 0)}).write_parquet(fp[m].with_suffix(".parquet"))
                fp[m].write_text(json.dumps(r, ensure_ascii=False), "utf-8")
                print(f"{D.bank} aug_{m} s{s} d{f}: AP {r['ap']:.4f} (인코더 {r0['ap']:.4f}, 최고 {best['val_ap']:.4f}@{best['step']}) {r['sec']}초", flush=True)
    print(f"AUG_DONE {(time.time() - t00) / 60:.1f}분", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
