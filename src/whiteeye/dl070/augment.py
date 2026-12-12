"""학습일 양성 임베딩 증강 — 임시 비교군(전종문 공식 구현이 저장소에 없어 최소 구현).

복제 · 보간 · GAN 은 day 1~4 양성 임베딩만 입력으로 받고 같은 수(n_new)를 만든다.
day 5 이후 임베딩은 이 파일의 함수에 들어오지 않는다.
"""
from __future__ import annotations

import torch
from torch import nn


def _base_index(n: int, n_new: int, gen):
    k, r = divmod(n_new, n)
    return torch.cat([torch.arange(n).repeat(k), torch.randperm(n, generator=gen)[:r]])


def replicate(P, n_new: int, gen):
    """단순 복제: 모든 양성을 같은 횟수로 복사(나머지는 무작위)."""
    return P[_base_index(len(P), n_new, gen).to(P.device)]


def interpolate(P, n_new: int, gen, knn: int = 5):
    """SMOTE 방식: 양성 i 와 가장 가까운 양성 k 개 중 하나 사이의 무작위 점."""
    D = torch.cdist(P, P)
    D.fill_diagonal_(float("inf"))
    near = D.topk(min(knn, len(P) - 1), largest=False).indices
    i = _base_index(len(P), n_new, gen).to(P.device)
    j = near[i, torch.randint(near.shape[1], (n_new,), generator=gen).to(P.device)]
    u = torch.rand(n_new, 1, generator=gen).to(P.device)
    return P[i] + u * (P[j] - P[i])


def wgan_gp(P, n_new: int, gen, cfg: dict, log=print, snaps=None):
    """작은 WGAN-GP. 정해진 횟수만 학습하고 내부 검증을 보지 않는다.
    snaps: {횟수: None} 을 주면 그 횟수의 표본을 따로 채운다(난수 흐름은 건드리지 않음)."""
    dev, d, z, h, bs = P.device, P.shape[1], cfg["noise"], cfg["hidden"], cfg["batch"]

    def mlp(i, o):
        return nn.Sequential(nn.Linear(i, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, o)).to(dev)

    def noise(n):
        return torch.randn(n, z, generator=gen).to(dev)

    G, C = mlp(z, d), mlp(d, 1)
    og = torch.optim.Adam(G.parameters(), lr=cfg["lr"], betas=(0.5, 0.9))
    oc = torch.optim.Adam(C.parameters(), lr=cfg["lr"], betas=(0.5, 0.9))
    hist = []
    for s in range(cfg["steps"]):
        for _ in range(cfg["critic_steps"]):
            real = P[torch.randint(len(P), (bs,), generator=gen).to(dev)]
            fake = G(noise(bs)).detach()
            a = torch.rand(bs, 1, generator=gen).to(dev)
            x = (a * real + (1 - a) * fake).requires_grad_(True)
            g = torch.autograd.grad(C(x).sum(), x, create_graph=True)[0]
            w = C(real).mean() - C(fake).mean()
            lc = -w + cfg["gp"] * ((g.norm(dim=1) - 1) ** 2).mean()
            oc.zero_grad(set_to_none=True)
            lc.backward()
            oc.step()
        lg = -C(G(noise(bs))).mean()
        og.zero_grad(set_to_none=True)
        lg.backward()
        og.step()
        if snaps is not None and s + 1 in snaps:
            with torch.no_grad():
                snaps[s + 1] = G(torch.randn(n_new, z, generator=torch.Generator().manual_seed(s)).to(dev))
        if s % 200 == 0 or s == cfg["steps"] - 1:
            hist.append({"step": s, "wasserstein": float(w.detach()), "critic_loss": float(lc.detach())})
    log(f"    GAN {cfg['steps']}회: 추정 거리 {hist[0]['wasserstein']:.3f} → {hist[-1]['wasserstein']:.3f}")
    with torch.no_grad():
        return G(noise(n_new)), hist


def gaussian(P, n_new: int, gen):
    """대조: 양성의 평균 · 공분산만 맞춘 정규 표본. GAN 이 이것보다 나아야 분포를 배웠다고 말할 수 있다."""
    m = P.mean(0)
    _, S, V = torch.linalg.svd((P - m).double() / max(len(P) - 1, 1) ** 0.5, full_matrices=False)
    return m + ((torch.randn(n_new, len(S), generator=gen).to(P.device).double() * S) @ V).to(P.dtype)


def diagnostics(P, A) -> dict:
    """증강 표본 점검: 학습 표본 복제(최근접 거리 ~0) · 모드 붕괴(서로 간 거리 비율이 작음) · 분포 차이."""
    Dp = torch.cdist(P, P)
    iu = torch.triu_indices(len(P), len(P), 1)
    real_nn = Dp.clone().fill_diagonal_(float("inf")).min(1).values
    new_nn = torch.cdist(A, P, compute_mode="donot_use_mm_for_euclid_dist").min(1).values
    Da = torch.cdist(A[:1000], A[:1000])
    ia = torch.triu_indices(len(Da), len(Da), 1)
    return {"n_real": len(P), "n_new": len(A),
            "real_nn_dist_median": float(real_nn.median()), "new_to_real_nn_dist_median": float(new_nn.median()),
            "share_copy_of_real": float((new_nn < 1e-4).float().mean()),
            "pairwise_dist_ratio_new_vs_real": float(Da[ia[0], ia[1]].mean() / Dp[iu[0], iu[1]].mean()),
            "mean_gap_rms": float((A.mean(0) - P.mean(0)).pow(2).mean().sqrt()),
            "std_ratio_mean": float((A.std(0) / P.std(0).clamp_min(1e-6)).mean())}
