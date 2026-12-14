"""E13: 임베딩 증강 재비교 — 모든 방법의 헤드 갱신 횟수를 같게 하고 조기 멈춤 없이 비교한다.

  python scripts/bank070/run_lab_aug.py --data <wk1212_012A> --out <L01_lab> [--seeds ...] [--folds ...]
- 인코더: 기존 gine_full 과 같은 구조 · 학습 방식(전체 특성, 하루 전체 배치, Adam, 양성 가중치 = 음성/양성), 800회 고정.
  겹마다 그 겹의 학습일만 본다. 거래 임베딩 = 분류 헤드 첫 선형층 출력(학습일 통계로 표준화).
- 헤드: 기존 증강 헤드와 같은 구조 · 학습률 · 배치. 갱신 횟수만 고정. 인코더마다 헤드 시드 3개.
- 증강 재료는 학습일 양성 임베딩만 쓴다. mult 배만큼 만들어 학습에 더한다(weighted 는 같은 비중의 가중치).
결과 형식은 run_lab.py 와 같아 compare_lab.py · curve_lab.py 로 읽는다. ap = 헤드 시드 평균, 점수 파일 = 헤드 시드 평균 로짓.
12/14 추가 기록(학습 절차 · 난수 · 설정 지문은 그대로): heads(헤드별 검증 · 학습 AP 와 양성 · 음성 손실 곡선, 최적 갱신),
exposure(실제 · 추가 양성이 배치에 든 횟수), embed(퍼짐 · 실제와의 거리 · 중복), nbr_response(이웃을 막거나 바꾸면 임베딩이 변하는 정도).
실패한 (시드, 날)은 _failed 에 남기고 다음으로 넘어간다.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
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


@torch.no_grad()
def neighbor_response(embed, F, f, idx, seed):
    """검증일 임베딩이 이웃에 반응하는가. 이웃을 없애거나(blocked) 계좌 자리를 섞은(rewired) 그래프로 다시 계산한 변화량 ÷ 임베딩의 원래 흩어짐.
    0 이면 이웃을 쓰지 않는 인코더다. 그래프는 원래대로 돌려놓는다."""
    ei, ea = F.graph(f)
    z, out = embed(f, idx), {}
    spread = float((z - z.mean(0)).norm(dim=1).mean().clamp_min(1e-12))
    p = torch.from_numpy(np.random.default_rng(1000 + seed).permutation(F.n_nodes)).to(ei.device)
    for k, g in {"blocked": (ei[:, :0], ea[:0]), "rewired": (p[ei], ea)}.items():
        F._g[f] = g
        out[k] = float((embed(f, idx) - z).norm(dim=1).mean()) / spread
    F._g[f] = (ei, ea)
    return out


@torch.no_grad()
def embed_stats(P, new, Vp):
    """augment.diagnostics 에 없는 값: 추가 표본끼리의 중복, 실제 양성이 덮이는 거리, 공분산 차이, 검증일 양성과의 거리(진단용, 선택에 쓰지 않음)."""
    nn1 = lambda a, b: float(torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist").min(1).values.median())  # noqa: E731
    r = {"n_train_pos": len(P), "std_mean": float(P.std(0).mean()), "val_pos_to_train_pos_nn_median": nn1(Vp, P)}
    if new is not None:
        c = torch.cov(P.T)
        r |= {"new_unique_share": len(torch.unique((new * 1e4).round(), dim=0)) / len(new), "real_to_new_nn_median": nn1(P, new),
              "cov_rel_error": float((torch.cov(new.T) - c).norm() / c.norm().clamp_min(1e-12)), "val_pos_to_new_nn_median": nn1(Vp, new)}
    return r


def fit_head(X, y, Xv, yv, pw, steps, every, seed, n_real=None):
    """갱신 횟수 고정. 반환: 검증 로짓 [평가 횟수, 행], AP 기록, 모델, 양성 노출 횟수.
    n_real: 앞의 n_real 행이 실제 학습 거래(나머지는 추가 표본). 학습 쪽 기록은 실제 행으로만 잰다."""
    n_real = len(X) if n_real is None else n_real
    yr = y[:n_real].cpu().numpy().astype(int)
    seen = torch.zeros(2, device=X.device)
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
            seen += torch.stack([y[b][b < n_real].sum(), y[b][b >= n_real].sum()])
            if k % every == 0:
                m.eval()
                with torch.no_grad():
                    S.append(m(Xv).squeeze(1).double().cpu().numpy())
                    st = m(X[:n_real]).squeeze(1).double().cpu().numpy()
                hist.append({"step": k, "val_ap": ap_auc(yv, S[-1])["average_precision"], "train_ap": ap_auc(yr, st)["average_precision"],
                             "nll_pos": float(np.logaddexp(0, -st[yr == 1]).mean()), "nll_neg": float(np.logaddexp(0, st[yr == 0]).mean())})
            if k >= steps:
                break
    return S, hist, m, seen.tolist()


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
    p.add_argument("--no-count-check", action="store_true", help="합성 시험용")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    D = L.load(a.data, not a.no_count_check)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    root, dev = Path(a.out) / D.data_version, a.device
    conf = {k: v for k, v in vars(a).items() if k in ("head_seeds", "mult", "steps", "every", "enc_steps", "gan_scale")}
    t00, fail = time.time(), 0

    def cell(s, f):                     # 들여쓰기를 바꾸지 않으려고 안쪽 반복 하나를 남긴다
        for f in (f,):
            fp = {m: root / f"aug_{m}" / f"s{s}_d{f}.json" for m in a.methods}
            sig = sha256_obj({"conf": conf, "enc": ENC, "gan": GAN, "seed": s, "day": f, "data": D.data_version})[:12]
            for m, q in fp.items():
                if q.exists() and json.loads(q.read_text("utf-8"))["signature"] != sig:
                    raise SystemExit(f"{q}: 다른 설정의 결과가 이미 있음")
            todo = [m for m, q in fp.items() if not q.exists()]
            if not todo:
                continue
            got = {}
            va = np.flatnonzero(D.day == f)

            def hook(model, F, Xt):
                Z = torch.zeros(len(Xt), model.f[0].out_features, device=dev)

                @torch.no_grad()
                def embed(d, i):
                    return model.f[0](torch.cat([Xt[i], F.z(model, i, Xt[i], int(d))], 1))

                for d in (*L.FOLDS[f], f):
                    i = torch.from_numpy(np.flatnonzero(D.day == d)).to(dev)
                    Z[i] = embed(d, i)
                got["Z"] = Z
                got["nbr"] = neighbor_response(embed, F, f, i, s)

            r0, _, _ = L.run_fold(D, {**ENC, "steps": a.enc_steps}, f, s, dev, hook=hook)
            tr = np.flatnonzero(np.isin(D.day, L.FOLDS[f]))
            Z = got["Z"]
            it = torch.from_numpy(tr).to(dev)
            Z = (Z - Z[it].mean(0)) / Z[it].std(0).clamp_min(1e-6)
            X, y, Xv, yv = Z[it], torch.from_numpy(D.y[tr].astype(np.float32)).to(dev), Z[torch.from_numpy(va).to(dev)], D.y[va]
            P, N = X[y == 1], X[y == 0]
            gan, tg = {}, time.time()
            if any(m.startswith("gan") for m in todo):
                # 남은 방법에 필요한 횟수까지만 학습한다. 표본은 중간 저장이라 더 길게 학습해도 2,000회 표본은 같다
                at = {k: max(1, int(k * a.gan_scale)) for k in (2000, 6000) if f"gan{k // 1000}k" in todo}
                snaps = {v: None for v in at.values()}
                torch.manual_seed(s)
                A.wgan_gp(P, len(P) * a.mult, torch.Generator().manual_seed(7000 + s), {**GAN, "steps": max(at.values())}, log=lambda *_: None, snaps=snaps)
                gan = {k: snaps[v] for k, v in at.items()}
            tg = time.time() - tg
            for m in todo:
                t0 = time.time()
                new, pw = make(m, P, N, a.mult, s, gan)
                Xa, ya = (X, y) if new is None else (torch.cat([X, new]), torch.cat([y, torch.ones(len(new), device=dev)]))
                out, H, trap, seen = [], [], [], []
                for h in range(a.head_seeds):
                    S, hist, net, sn = fit_head(Xa, ya, Xv, yv, pw, a.steps, a.every, 100 * s + h, len(X))
                    keep = max(1, round(0.2 * len(S)))
                    out.append(np.mean(S[-keep:], 0))
                    H.append(hist)
                    seen.append(sn)
                    with torch.no_grad():
                        trap.append(ap_auc(D.y[tr], net(X).squeeze(1).double().cpu().numpy())["average_precision"])
                aps = [ap_auc(yv, o)["average_precision"] for o in out]
                hist = [{"step": x[0]["step"], "val_ap": float(np.mean([z["val_ap"] for z in x]))} for x in zip(*H)]
                best = max(hist, key=lambda z: z["val_ap"])
                r = {"val_day": f, "seed": s, "n_pos_val": int(yv.sum()), "ap": float(np.mean(aps)), "ap_heads": aps, "ap_last": hist[-1]["val_ap"],
                     "ap_best": best["val_ap"], "best_step": best["step"], "train_ap": float(np.mean(trap)), "sec": round(time.time() - t0, 1),
                     "encoder_ap": r0["ap"], "enc_sec": r0["sec"], "gan_sec": round(tg, 1), "n_pos_train": len(P), "n_new": 0 if new is None else len(new), "pos_weight": pw,
                     "diagnostics": None if new is None else A.diagnostics(P, new), "group": "aug", "name": f"aug_{m}", "bank": D.bank,
                     "data_version": D.data_version, "signature": sig, "config": conf, "history": hist, "commit": commit, "device": str(dev),
                     "heads": H, "best_step_heads": [max(x, key=lambda z: z["val_ap"])["step"] for x in H],
                     "exposure": {"updates": a.steps, "n_train": len(Xa), "updates_per_epoch": -(-len(Xa) // 4096),
                                  "real_pos_seen": float(np.mean([q[0] for q in seen])), "new_pos_seen": float(np.mean([q[1] for q in seen]))},
                     "embed": embed_stats(P, new, Xv[torch.from_numpy(yv == 1).to(dev)]), "nbr_response": got["nbr"]}
                fp[m].parent.mkdir(parents=True, exist_ok=True)
                pl.DataFrame({"tx_id": D.tx_id[va], "score": np.mean(out, 0)}).write_parquet(fp[m].with_suffix(".parquet"))
                fp[m].write_text(json.dumps(r, ensure_ascii=False), "utf-8")
                print(f"{D.bank} aug_{m} s{s} d{f}: AP {r['ap']:.4f} (인코더 {r0['ap']:.4f}, 최고 {best['val_ap']:.4f}@{best['step']}) {r['sec']}초", flush=True)

    for s in a.seeds:
        for f in a.folds:
            try:
                cell(s, f)
            except Exception as e:  # noqa: BLE001  실패를 남기고 다음 칸으로(서명이 다르면 SystemExit 이라 여기서 잡히지 않고 멈춘다)
                fail += 1
                print(f"!! {D.bank} aug s{s} d{f} 실패: {e}", flush=True)
                (root / "_failed").mkdir(parents=True, exist_ok=True)
                (root / "_failed" / f"aug_s{s}_d{f}.txt").write_text(traceback.format_exc(), "utf-8")
                torch.cuda.empty_cache()
    print(f"AUG_DONE 실패 {fail}, {(time.time() - t00) / 60:.1f}분", flush=True)
    return int(fail > 0)


if __name__ == "__main__":
    raise SystemExit(main())
