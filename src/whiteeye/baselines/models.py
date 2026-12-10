"""기준 모델 — LightGBM · MLP · Residual MLP. 손실 · 표본 가중치 · 라벨 마스크를 같은 인터페이스로 받는다.

특성 묶음(feature_set)
  basic   : 거래 자체 특성(금액 · 통화 · 지급방식 · 시각 · 같은 은행 등) + 계좌 법인 유형
  hist    : basic + 계좌 과거 이력(엄격히 이전: 건수 · 금액 · 시간 간격 · 금액 변화). 관계 특성은 뺀다
  relhist : basic + 계좌 과거 이력(엄격히 이전) + 관계(거래쌍 반복 · 역방향) + 전날까지의 그래프 구조 통계
  관계 특성 = 거래상대 고유 수(*_uniq) · 거래쌍(pair_*) · 스냅샷 그래프(snap_*)  (features.build.is_graph_feature)
조기 종료 · 에폭 선택은 Train 내부 홀드아웃에서만 한다(Val 은 비교용으로 보존).
"""
from __future__ import annotations

import time

import numpy as np

from ..evaluate import ap_auc
from .losses import lgbm_focal_objective, torch_loss

TX_PREFIX = ("log_amt", "amt_is_integer", "cross_currency", "same_bank", "self_tx", "hour", "weekday",
             "payment_format_code", "payment_currency_code", "receiving_currency_code",
             "src_entity_type", "dst_entity_type")


def _is_relation(c: str) -> bool:
    # features.build.is_graph_feature 와 같은 규칙 (polars 의존 없이 쓰려고 여기 둔다)
    return c.startswith("snap_") or c.startswith("pair_") or c.endswith("_uniq")


def feature_sets(all_cols: list[str]) -> dict[str, list[str]]:
    basic = [c for c in all_cols if c.startswith(TX_PREFIX)]
    hist = [c for c in all_cols if c in basic or not _is_relation(c)]
    return {"basic": basic, "hist": hist, "relhist": list(all_cols)}


# ---------------------------------------------------------------------------- LightGBM
def train_lgbm(Xtr, ytr, Xho, yho, params: dict, seed: int = 42, weight=None, loss: str = "bce",
               feature_names=None, log=print):
    import lightgbm as lgb
    p = dict(params)
    n_est = p.pop("n_estimators", 400)
    es = p.pop("early_stopping_rounds", 50)
    if loss == "weighted_bce":
        p["scale_pos_weight"] = float((len(ytr) - ytr.sum()) / max(ytr.sum(), 1))
    if loss == "focal":
        p["objective"] = lgbm_focal_objective(p.pop("focal_alpha", 0.25), p.pop("focal_gamma", 2.0))
    else:
        p.pop("focal_alpha", None); p.pop("focal_gamma", None)
    m = lgb.LGBMClassifier(n_estimators=n_est, random_state=seed, verbose=-1, n_jobs=-1, **p)
    m.fit(Xtr, ytr, sample_weight=weight, eval_set=[(Xho, yho)], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(es, verbose=False)], feature_name=feature_names or "auto")
    log(f"  lgbm best_iter {m.best_iteration_}")
    return m


def predict_lgbm(m, X) -> np.ndarray:
    """원점수(raw margin). 사용자 정의 목적함수(focal)일 때도 같은 척도."""
    return m.predict(X, raw_score=True, num_iteration=m.best_iteration_)


# ---------------------------------------------------------------------------- MLP · Residual MLP
def build_mlp(d_in: int, arch: str = "mlp", hidden=(128, 64), width: int = 128, blocks: int = 3, dropout: float = 0.1):
    from torch import nn

    if arch == "mlp":
        layers, prev = [], d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        return nn.Sequential(*layers, nn.Linear(prev, 1))

    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.f = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w * 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(w * 2, w))

        def forward(self, x):
            return x + self.f(x)

    class ResMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(d_in, width)
            self.blocks = nn.Sequential(*[Block(width) for _ in range(blocks)])
            self.out = nn.Sequential(nn.LayerNorm(width), nn.ReLU(), nn.Linear(width, 1))

        def forward(self, x):
            return self.out(self.blocks(self.inp(x)))

    if arch == "resmlp":
        return ResMLP()
    raise ValueError(arch)


def train_torch(Xtr, ytr, Xho, yho, cfg: dict, seed: int = 42, loss: str = "bce", weight=None, mask=None,
                device: str | None = None, ckpt_path=None, log=print):
    """미니배치 학습. 에폭마다 홀드아웃 AP 로 최고 상태 보관(조기 종료 patience).
    ckpt_path 를 주면 에폭마다 저장하고, 있으면 이어서 학습(Colab 세션 끊김 대비)."""
    import torch
    torch.manual_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_mlp(Xtr.shape[1], cfg.get("arch", "mlp"), tuple(cfg.get("hidden", (128, 64))),
                      cfg.get("width", 128), cfg.get("blocks", 3), cfg.get("dropout", 0.1)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 1e-5))
    n_pos = float((ytr * (mask if mask is not None else 1)).sum())
    # weighted_bce: cfg["pos_weight"] 가 있으면 그 값(예: 5), 없으면 음성/양성 비율
    pos_weight = (float(cfg["pos_weight"]) if cfg.get("pos_weight") else (len(ytr) - ytr.sum()) / max(n_pos, 1.0))         if loss == "weighted_bce" else None
    Xt = torch.from_numpy(Xtr)
    yt = torch.from_numpy(ytr.astype(np.float32))
    wt = torch.from_numpy(np.asarray(weight, dtype=np.float32)) if weight is not None else None
    mt = torch.from_numpy(np.asarray(mask, dtype=np.float32)) if mask is not None else None
    g = torch.Generator().manual_seed(seed)
    start_ep, best, best_state, bad, hist = 0, -1.0, None, 0, []
    if ckpt_path is not None and __import__("os").path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_ep, best, best_state, bad, hist = ck["epoch"] + 1, ck["best"], ck["best_state"], ck["bad"], ck["hist"]
        g.set_state(ck["gen"].cpu())  # map_location=cuda 로 읽으면 GPU 로 옮겨져 set_state 가 실패(Colab T4 에서 확인)
        log(f"  체크포인트에서 이어서 학습: epoch {start_ep}")
    bs = cfg.get("batch_size", 4096)
    for ep in range(start_ep, cfg.get("epochs", 10)):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            xb, yb = Xt[idx].to(dev, non_blocking=True), yt[idx].to(dev)
            l = torch_loss(loss, model(xb).squeeze(1), yb,
                           weight=wt[idx].to(dev) if wt is not None else None,
                           mask=mt[idx].to(dev) if mt is not None else None,
                           pos_weight=pos_weight, alpha=cfg.get("focal_alpha", 0.25), gamma=cfg.get("focal_gamma", 2.0))
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
            tot += float(l) * len(idx)
        s_ho = predict_torch(model, Xho, device=dev)
        ap = ap_auc(yho, s_ho)["average_precision"] or 0.0
        hist.append({"epoch": ep, "train_loss": tot / len(Xt), "holdout_ap": ap, "sec": round(time.perf_counter() - t0, 2)})
        log(f"  epoch {ep}: loss {tot / len(Xt):.5f} holdout AP {ap:.4f} ({hist[-1]['sec']}s)")
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ckpt_path is not None:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "best": best,
                        "best_state": best_state, "bad": bad, "hist": hist, "gen": g.get_state()}, ckpt_path)
        if bad >= cfg.get("patience", 3):
            break
    model.load_state_dict(best_state)
    model.history = hist
    return model


def predict_torch(model, X, bs: int = 65536, device=None) -> np.ndarray:
    """원점수 = 로짓(시그모이드 전)."""
    import torch
    dev = device or next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.from_numpy(X[i:i + bs]).to(dev)).squeeze(1).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)
