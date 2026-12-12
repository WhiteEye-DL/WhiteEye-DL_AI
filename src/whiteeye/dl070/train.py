"""학습 루프 — 전체 데이터를 장치 텐서로 올려 배치 슬라이싱. 조기 종료 · 최고 상태 선택은 day 5 AP 만 본다.

모델: baselines.models.build_mlp, models.snapshot_gnn.EdgeGNN, 그리고 EdgeGNN 의 층만 바꾼 pyg_models(gat_pyg · pna_pyg).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..baselines.losses import torch_loss
from ..baselines.models import build_mlp
from ..evaluate import ap_auc
from .data import INNER_DAY, TRAIN_DAYS, Bank070

SCORE_DAYS = (5, 6, 7)
CONTROLS = (None, "nomsg", "noedge", "nodeperm", "nodeperm_daily", "rewire")


def permute_labels(y, day, seed: int) -> np.ndarray:
    """통제: day 1~5 라벨을 같은 날짜 안에서 섞는다(날짜별 양성 수 유지).
    조기 종료 · 선택까지 섞은 라벨로 하므로 '에폭 중 최고 9/6 AP' 의 무작위 분포가 된다(F_redteam CONTROLS G2)."""
    rng = np.random.default_rng(seed)
    out = y.copy()
    for d in (*TRAIN_DAYS, INNER_DAY):
        i = np.flatnonzero(day == d)
        out[i] = y[rng.permutation(i)]
    return out


def inject_signal(X, names, y, day, cfg: dict, seed: int = 0) -> np.ndarray:
    """양성 대조: day 1~5 양성 일부의 특성 1개를 +shift 표준편차 옮긴 복사본(CONTROLS G4). 평가일은 건드리지 않는다.
    9/6 AP 가 무작위를 뚜렷이 넘지 못하면 학습 코드 결함이다. 이 실행의 평가일 점수는 쓰지 않는다."""
    X = X.copy()
    pos = np.flatnonzero((y == 1) & (day >= 1) & (day <= INNER_DAY))
    pick = pos[np.random.default_rng(seed).random(len(pos)) < cfg["share"]]
    X[pick, names.index(cfg["feature"])] += cfg["shift"]
    return X


class Best:
    def __init__(self, patience):
        self.ap, self.epoch, self.state, self.bad, self.patience = -1.0, -1, None, 0, patience

    def step(self, ap, ep, model) -> bool:
        """최고면 상태 보관. 더 볼 필요가 없으면 True."""
        if ap > self.ap:
            self.ap, self.epoch, self.bad = ap, ep, 0
            self.state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.bad += 1
        return self.bad >= self.patience


def _ap(y, s) -> float:
    if not np.isfinite(s).all():
        raise FloatingPointError("내부 검증 점수에 NaN/inf")
    return ap_auc(y, s)["average_precision"] or 0.0


def _seed(seed, dev):
    torch.manual_seed(seed)
    if torch.device(dev).type == "cuda":
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_dense(model, X, bs: int = 65536) -> np.ndarray:
    model.eval()
    return torch.cat([model(X[i:i + bs]).squeeze(1).double() for i in range(0, len(X), bs)]).cpu().numpy()


def fit_dense(Xtr, ytr, Xin, yin, cfg: dict, seed: int, dev, pos_weight=None, log=print):
    """Residual MLP · 증강 헤드 공용 미니배치 학습(AdamW). 입력은 이미 장치에 있는 텐서, yin 은 numpy."""
    _seed(seed, dev)
    model = build_mlp(Xtr.shape[1], cfg["arch"], tuple(cfg.get("hidden", (128, 64))), cfg.get("width", 128),
                      cfg.get("blocks", 3), cfg.get("dropout", 0.1)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    loss = "weighted_bce" if pos_weight else cfg["loss"]
    best, hist, bs, n = Best(cfg["patience"]), [], cfg["batch_size"], len(Xtr)
    for ep in range(cfg["epochs"]):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n, generator=gen).to(dev)
        tot = torch.zeros((), device=dev)
        for i in range(0, n, bs):
            ix = perm[i:i + bs]
            l = torch_loss(loss, model(Xtr[ix]).squeeze(1), ytr[ix], pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
            tot += l.detach() * len(ix)
        ap = _ap(yin, predict_dense(model, Xin))
        hist.append({"epoch": ep, "train_loss": float(tot) / n, "inner_ap": ap, "sec": round(time.perf_counter() - t0, 3)})
        stop = best.step(ap, ep, model)
        if ep % 10 == 0 or stop:
            log(f"    epoch {ep}: loss {hist[-1]['train_loss']:.5f} 9/6 AP {ap:.5f} (최고 {best.ap:.5f} @ {best.epoch})")
        if stop:
            break
    model.load_state_dict(best.state)
    return model, hist, best


# ---------------------------------------------------------------------------- GNN (torch_geometric 은 이때만 필요)
def relational_task(D: Bank070, cfg: dict, seed: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """관계형 양성 대조(CONTROLS G4): 메시지 전달이 되어야만 풀리는 과제. 실제 라벨은 쓰지 않는다(날짜별 양성 수만 맞춤).

    - 거래마다 표식 열을 만들고 일부 과거 거래에만 1 을 준다. 표식은 메시지 간선에만 넣고 대상 거래 입력에는 없다.
    - 라벨(day 1~5): 수취 계좌가 **바로 전날** 표식 거래를 받았으면 1. 표식은 날마다 새로 뽑으므로 계좌를 외워서는 맞힐 수 없다
      (한 번 표식이 붙으면 계속 양성인 라벨은 간선을 섞어도 계좌 외우기로 풀려서 쓰지 않는다 — 시험에서 확인).
    - 날짜별 양성이 실제 양성 수 × pos_multiple 이 될 때까지 표식을 늘린다.
    반환: (라벨, 표식 열, 요약)
    """
    rng = np.random.default_rng(3000 + seed)
    _, di = np.unique(D.dst, return_inverse=True)
    mark = np.zeros(len(D.day), np.float32)
    y = np.full(len(D.day), -1, np.int8)
    pos = {}
    for d in (*TRAIN_DAYS, INNER_DAY):
        today = np.flatnonzero(D.day == d)
        n_in = np.bincount(di[today], minlength=di.max() + 1)
        want, got, chosen = int((D.y[today] == 1).sum() * cfg["pos_multiple"]), 0, set()
        for i in rng.permutation(np.flatnonzero(D.day == d - 1)):
            k = int(n_in[di[i]])
            if got >= want:
                break
            if di[i] in chosen or not 0 < k <= max(1, want - got):      # 오늘 받지 않거나 남은 양성보다 많이 받는 계좌는 건너뜀
                continue
            mark[i] = 1
            chosen.add(di[i])
            got += k
        y[today] = np.isin(di[today], list(chosen)).astype(np.int8)
        pos[int(d)] = got
    return y, mark, {"n_marked_edges": int(mark.sum()), "pos_by_day": pos}


def build_graph(D: Bank070, y, features: str, cfg: dict, device, control=None, seed: int = 42, edge_extra=None):
    """SnapshotData(날짜 d 대상 ← d 이전 날짜 거래만) + 통제 조건 + 날짜별 그래프 보관."""
    from ..models.snapshot_train import SnapshotData

    class Graph070(SnapshotData):
        def __init__(self, x_target, x_edge):
            if control not in CONTROLS:
                raise ValueError(control)
            sp = np.where(np.isin(D.day, TRAIN_DAYS), "train", np.where(D.day == INNER_DAY, "val", "other"))
            super().__init__(D.src, D.dst, D.day, np.maximum(y, 0), x_target, x_edge, sp, device)
            self.m_src, self.m_dst = self.src, self.dst      # 메시지 그래프 쪽 끝점. 대상 거래 끝점은 바꾸지 않는다
            rng = np.random.default_rng(1000 + seed)
            if control == "nodeperm":
                p = torch.from_numpy(rng.permutation(self.n_nodes)).to(self.dev)
                self.m_src, self.m_dst = p[self.src], p[self.dst]
            elif control == "rewire":
                ix = np.arange(len(self.day))
                for d in np.unique(self.day):
                    i = np.flatnonzero(self.day == d)
                    ix[i] = rng.permutation(i)
                self.m_dst = self.dst[torch.from_numpy(ix).to(self.dev)]
            self._g = {}

        def snapshot(self, d: int, window_days=None):
            if d not in self._g:
                if control == "nomsg":
                    self._g[d] = (torch.empty(2, 0, dtype=torch.long, device=self.dev), self.xe[:0])
                else:
                    m = np.flatnonzero(self.day < d)         # 엄격히 이전 날짜만(같은 날 거래도 제외)
                    ix = torch.from_numpy(m).to(self.dev)
                    ea = self.xe[ix]
                    ea[:, -1] = torch.from_numpy((d - self.day[m]).astype(np.float32)).to(self.dev) / 10.0
                    if control == "noedge":
                        ea = torch.zeros_like(ea)
                    s, t = self.m_src[ix], self.m_dst[ix]
                    if control == "nodeperm_daily":          # 날마다 다른 자리로 바꿔 '늘 같은 엉뚱한 이력'을 계좌 이름표로 외우지 못하게 한다
                        p = torch.from_numpy(np.random.default_rng([1000 + seed, d]).permutation(self.n_nodes)).to(self.dev)
                        s, t = p[s], p[t]
                    self._g[d] = (torch.stack([s, t]), ea)
            return self._g[d]

    xt, names = D.matrix(features)
    xe, _ = D.matrix(cfg["edge_features"])
    if edge_extra is not None:          # 메시지 간선에만 붙는 열(관계형 양성 대조)
        xe = np.concatenate([xe, edge_extra[:, None]], 1)
    return Graph070(xt, xe), names


def new_gnn(kind: str, G, cfg: dict):
    from .pyg_models import build_gnn
    return build_gnn(kind, G.xe.shape[1], G.xt.shape[1], cfg, G.snapshot(max(TRAIN_DAYS))[0], G.n_nodes).to(G.dev)


def fit_gnn(G, cfg: dict, seed: int, log=print, kind: str = "gine"):
    """models.snapshot_train.train_snapshot_gnn 과 같은 절차(하루 = 전체 배치 1회, Adam)에 조기 종료와 손실 기록을 더했다."""
    from ..models.snapshot_train import predict_days
    _seed(seed, G.dev)
    model = new_gnn(kind, G, cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    tr, ho = G.split == "train", G.split == "val"
    pw = float((tr.sum() - G.y_np[tr].sum()) / max(G.y_np[tr].sum(), 1))
    best, hist = Best(cfg["patience"]), []
    tgt = {d: G.targets(d) for d in TRAIN_DAYS}
    for ep in range(cfg["epochs"]):
        t0 = time.perf_counter()
        model.train()
        tot = torch.zeros((), device=G.dev)
        for d in TRAIN_DAYS:
            (ei, ea), m = G.snapshot(d), tgt[d]
            l = torch_loss(cfg["loss"], model(G.x0, ei, ea, G.src[m], G.dst[m], G.xt[m]), G.y[m], pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
            tot += l.detach()
        ap = _ap(G.y_np[ho], predict_days(model, G, [INNER_DAY])[ho])
        hist.append({"epoch": ep, "train_loss": float(tot) / len(TRAIN_DAYS), "inner_ap": ap,
                     "sec": round(time.perf_counter() - t0, 3)})
        stop = best.step(ap, ep, model)
        if ep % 20 == 0 or stop:
            log(f"    epoch {ep}: loss {hist[-1]['train_loss']:.5f} 9/6 AP {ap:.5f} (최고 {best.ap:.5f} @ {best.epoch})")
        if stop:
            break
    model.load_state_dict(best.state)
    return model, hist, best


@torch.no_grad()
def edge_embeddings(model, G, days) -> torch.Tensor:
    """고정 인코더의 거래 임베딩 = 분류기 첫 선형층 출력(hidden 차원). 날짜별로 같은 인과 그래프를 쓴다."""
    model.eval()
    out = torch.zeros(len(G.day), model.cls[0].out_features, device=G.dev)
    for d in days:
        ei, ea = G.snapshot(int(d))
        m = G.targets(int(d))
        h = model.embed(G.x0, ei, ea)
        out[m] = model.cls[0](torch.cat([h[G.src[m]], h[G.dst[m]], G.xt[m]], 1))
    return out
