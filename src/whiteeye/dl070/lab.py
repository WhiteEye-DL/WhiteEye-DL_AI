"""딥러닝 원인 분석용 공용 실험 코드 — 한 번에 한 요소만 바꾸기 위해 모든 모델이 같은 학습 절차를 쓴다.

기존 train.py 와 다른 점(비교를 공정하게 하려는 것)
- MLP · GINE · 이웃 인코더가 같은 배치 크기 · 갱신 횟수 · 최적화 · 손실 · 분류 헤드를 쓴다.
- 조기 종료로 9/6 최고 에폭을 고르지 않는다. 갱신 횟수를 정해 두고 마지막 구간 점수를 평균한다(최고값도 참고로 기록).
- 시간 순서 검증 3겹: 9/2~3 → 9/4, 9/2~4 → 9/5, 9/2~5 → 9/6. 변환 통계는 겹마다 그 학습일로만 다시 구한다.
- 평가일(9/7~8) 라벨은 load_bank070 이 주지 않으므로 여기서도 볼 수 없다.

이웃 인코더(nbr): 대상 거래마다 네 역할(보낸 계좌의 송금 · 수취, 받은 계좌의 수취 · 송금)의 최근 K 건을 모은다.
1-hop 시간 그래프 신경망과 같고, 이웃마다 '상대가 이번 거래의 상대와 같은가'(pair) 표시를 줄 수 있다.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from ..baselines.fit_range import FitStats
from ..baselines.losses import torch_loss
from ..baselines.models import build_mlp
from ..evaluate import ap_auc
from .data import Bank070, load_bank070

FOLDS = {3: (1, 2), 4: (1, 2, 3), 5: (1, 2, 3, 4)}      # 검증일 → 학습일
ROLES = ("src_out", "src_in", "dst_in", "dst_out")
BASE = dict(target="tx", edge="tx", enc="none", head="resmlp", width=128, blocks=3, dropout=0.1, hidden=64, layers=2,
            cutoff="day", pair=False, count=True, k=32, agg="mean", time="log", fuse="concat", gine_aggr="sum", shuffle_nbr=False,
            opt="adamw", lr=1e-3, wd=1e-5, batch=4096, steps=1500, n_eval=30, tail=0.2, loss="bce", pos_weight=None,
            pos_per_batch=0, clip=None, permute=False, lgbm=None, drop=(), xform="std", relinj=0, hist="minute")


# ---------------------------------------------------------------------------- 데이터
def load(data_dir, check_counts=True) -> Bank070:
    D = load_bank070(data_dir, check_counts)
    t = (pl.scan_parquet(Path(data_dir) / "edges.parquet").select(pl.col("tx_id").cast(pl.Int64), "t")
         .filter(pl.col("tx_id").is_in(pl.Series(D.tx_id).implode())).sort("tx_id").collect())
    if not np.array_equal(t["tx_id"].to_numpy(), D.tx_id):
        raise ValueError("t 와 거래 정렬이 다름")
    D.t = t["t"].to_numpy().astype(np.int64)
    if (D.t // 1440 != D.day).any():
        raise ValueError("t 와 day 가 맞지 않음")
    return D


def fold_matrix(D: Bank070, fs: str, train_days, drop=(), xform="std") -> np.ndarray:
    """그 겹의 학습일로만 적합한 변환.
    drop: 뺄 원래 열 이름(그 열의 one-hot · 결측 표시도 함께 뺀다).
    xform: std = 부호 보존 log1p + 표준화(기존) · clip = std 뒤 학습일 0.1~99.9% 범위로 자름 · quantile = 학습일 순위 → 정규 점수"""
    rows = np.flatnonzero(np.isin(D.day, train_days))
    D._fit, D._cache = FitStats.fit(D.X[rows], D.cols, D.cat_cols, D.day[rows]), {}
    M, names = D.matrix(fs)
    D._fit, D._cache = None, {}
    miss = set(drop) - set(D.cols)
    if miss:
        raise KeyError(f"없는 열 {miss}")
    keep = [i for i, n in enumerate(names) if not any(n == c or n.startswith(c + "=") or n == c + "_isna" for c in drop)]
    M = M[:, keep]
    if xform == "std":
        return M
    num = [k for k, i in enumerate(keep) if "=" not in names[i] and not names[i].endswith("_isna")]
    for k in num:
        v = np.sort(M[rows, k])
        if xform == "clip":
            M[:, k] = np.clip(M[:, k], v[int(0.001 * (len(v) - 1))], v[int(0.999 * (len(v) - 1))])
        elif xform == "quantile":                  # 동점은 가운데 순위
            from scipy.special import ndtri
            q = (np.searchsorted(v, M[:, k], "left") + np.searchsorted(v, M[:, k], "right")) / (2 * len(v))
            M[:, k] = ndtri(np.clip(q, 0.5 / len(v), 1 - 0.5 / len(v)))
        else:
            raise ValueError(xform)
    return M


def day_history(D: Bank070) -> Bank070:
    """이력 · 관계 열을 **전날까지의 거래로만** 다시 계산한 복사본(E04 통제군). 파일의 열은 직전 분까지 본다.
    건수 · 금액 · 고유 상대 · 최근 창은 대상 날짜 0시 기준이다. 마지막 거래 뒤 시간과 계좌 나이만 대상 거래 시각까지 잰다(시각은 거래 정보에 이미 있음).
    snap_* 와 관측 표시는 원래부터 전날까지라 그대로 둔다. features/ 코드는 데이터 버전 해시에 들어가므로 고치지 않고 불러 쓴다."""
    if getattr(D, "_day_hist", None) is not None:
        return D._day_hist
    from dataclasses import replace

    from ..data.bank070 import _hide_unseen
    from ..features.history import _tables, compute_account_features, compute_pair_features
    ix = {c: j for j, c in enumerate(D.cols)}
    amt = np.expm1(np.nan_to_num(D.X[:, ix["log_amt_paid_usd"]].astype(np.float64)))
    h = pl.DataFrame({"tx_id": np.arange(len(D.t)), "t": D.t, "src": D.src.astype(np.int64), "dst": D.dst.astype(np.int64), "amt": amt})
    day0 = D.day.astype(np.int64) * 1440
    # 같은 날 거래를 모두 0시로 옮기면, 엄격히 이전만 보는 공통 코드가 전날까지의 거래만 센다
    q = h.with_columns(pl.Series("t", day0))
    first = pl.concat([h.select(pl.col(w).alias("k"), "t") for w in ("src", "dst")]).group_by("k").agg(pl.col("t").min())
    ft = np.full(int(max(h["src"].max(), h["dst"].max())) + 1, np.iinfo(np.int64).max)
    ft[first["k"].to_numpy()] = first["t"].to_numpy()
    tabs, off, out = _tables(h), pl.Series(D.t - day0).cast(pl.Float32), h.select("tx_id")
    log_amt = pl.Series(D.X[:, ix["log_amt_paid_usd"]])
    for who, role in (("src", "out"), ("dst", "in")):
        a = compute_account_features(q, who, tabs)
        f0 = ft[h[who].to_numpy()]
        seen = f0 < day0
        age0 = pl.Series(np.where(seen, day0 - f0, np.nan)).cast(pl.Float32)
        out = out.hstack(a.drop("tx_id").with_columns(
            (age0 + off).alias(f"{who}_age"),
            *[(pl.col(c) + off).alias(c) for c in a.columns if "dt_last" in c],
            (pl.col(f"{who}_{role}_cnt_1440m") / (pl.col(f"{who}_{role}_cnt") / (age0 / 1440).clip(lower_bound=1.0))).cast(pl.Float32)
            .alias(f"{who}_{role}_activity_ratio_24h"),
            pl.when(pl.col(f"{who}_{role}_cnt") > 0).then(log_amt - (pl.col(f"{who}_{role}_amt_mean") + 1).log()).cast(pl.Float32)
            .alias(f"amt_vs_{who}_{role}_mean_log")))
    # 거래쌍은 공통 함수가 표를 안에서 만들므로 시각을 0시로 옮긴 거래를 그대로 넣는다. 직전 간격은 실제 시각으로 다시 잰다
    p = compute_pair_features(q)
    last = h.select("src", "dst", "t", (pl.col("t") // 1440 * 1440).alias("d0")).group_by("src", "dst", "d0").agg(pl.col("t").max()).sort("d0")
    lt = (q.select("tx_id", "src", "dst", pl.col("t").alias("d0")).sort("d0")
          .join_asof(last, on="d0", by=["src", "dst"], strategy="backward", allow_exact_matches=False, check_sortedness=False).sort("tx_id")["t"])
    out = out.hstack(p.drop("tx_id").with_columns((pl.Series(D.t) - lt).cast(pl.Float32).alias("pair_dt_last")))
    keep = [c for c in D.cols if c.startswith("snap_") or c.endswith(("_full_view", "_snap_seen"))]
    out = out.with_columns([pl.Series(c, D.X[:, ix[c]]).fill_nan(None) for c in keep])
    if {"src_full_view", "dst_full_view"} <= set(keep):          # 타행 계좌의 '본 것 없음'은 0 이 아니라 빈 값(원래 정의)
        out = _hide_unseen(out)
    todo = [c for g in ("history", "relation") for c in D.groups[g] if c not in keep]
    X = D.X.copy()
    for c in todo:                                               # 다시 계산하지 못한 열이 있으면 여기서 멈춘다
        X[:, ix[c]] = out[c].cast(pl.Float32).fill_null(np.nan).to_numpy()
    X[~np.isfinite(X)] = np.nan
    E = replace(D, X=X, _fit=None, _cache={})
    E.t = D.t
    D._day_hist = E
    return E


def neighbor_index(acct_e, acct_q, t, tq, k):
    """계좌 acct_q 의 시각 tq 보다 **엄격히 앞선** 간선 중 최근 k 건의 번호(-1 = 없음)와 전체 건수.
    acct_e · t: 간선의 계좌와 시각. tq: 대상의 기준 시각."""
    o = np.lexsort((t, acct_e))
    big = int(max(t.max(), tq.max())) + 2
    key = acct_e[o].astype(np.int64) * big + t[o]
    hi = np.searchsorted(key, acct_q.astype(np.int64) * big + tq, "left")        # 같은 시각은 빠진다
    lo = np.searchsorted(key, acct_q.astype(np.int64) * big, "left")
    n = hi - lo
    pos = hi[:, None] - 1 - np.arange(k)[None, :]
    return np.where(pos >= lo[:, None], o[np.maximum(pos, 0)], -1).astype(np.int32), n.astype(np.int64)


def neighbors(D: Bank070, k: int, cutoff: str):
    """역할별 (이웃 번호, 전체 건수, 상대가 같은지). cutoff: day = 전날까지, minute = 같은 분 앞까지."""
    n = len(D.day)
    _, inv = np.unique(np.concatenate([D.src, D.dst]), return_inverse=True)
    s, d = inv[:n], inv[n:]
    tq = {"day": D.day.astype(np.int64) * 1440, "minute": D.t}[cutoff]
    spec = {"src_out": (s, s, d, d), "src_in": (d, s, s, d), "dst_in": (d, d, s, s), "dst_out": (s, d, d, s)}
    out = []
    for r in ROLES:
        acct_e, acct_q, other_e, other_q = spec[r]
        ix, cnt = neighbor_index(acct_e, acct_q, D.t, tq, k)
        out.append((ix, cnt, (ix >= 0) & (other_e[np.maximum(ix, 0)] == other_q[:, None])))
    return out


# ---------------------------------------------------------------------------- 모델
GRAPH = ("gine", "pna")                  # 전날까지의 전체 그래프를 쓰는 모델
PNA = {"aggregators": ["mean", "min", "max", "std"], "scalers": ["identity", "amplification", "attenuation"], "towers": 1}


class NbrEncoder(nn.Module):
    """이웃 거래 토큰 → 역할별 집계 → 이어 붙이기."""

    def __init__(self, d_edge, d_target, c):
        super().__init__()
        h = c["hidden"]
        self.c = c
        self.n_t = {"none": 0, "log": 1, "sin": 1 + 16}[c["time"]]
        self.tok = nn.Sequential(nn.Linear(d_edge + self.n_t + int(c["pair"]), h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.role = nn.Parameter(torch.zeros(4, h))
        if c["agg"] == "attn":
            self.q, self.kv = nn.Linear(d_target, h), nn.Linear(h, 2 * h)
        self.out_dim = 4 * h + 4 * int(c["count"])
        self.register_buffer("freq", torch.exp(torch.linspace(0, -np.log(20000.0), 8)))

    def forward(self, xt, nb):
        """nb = (이웃 특성 [B,4,K,d], 시간 차 분 [B,4,K], pair [B,4,K], 마스크 [B,4,K], 건수 [B,4])"""
        xe, dt, pair, m, cnt = nb
        parts = [xe]
        if self.n_t:
            parts.append(torch.log1p(dt)[..., None] / 5.0)
        if self.c["time"] == "sin":
            a = dt[..., None] * self.freq
            parts += [torch.sin(a), torch.cos(a)]
        if self.c["pair"]:
            parts.append(pair[..., None])
        v = self.tok(torch.cat(parts, -1)) + self.role[None, :, None]
        w = m[..., None]
        if self.c["agg"] == "sum":
            z = (v * w).sum(2)
        elif self.c["agg"] == "mean":
            z = (v * w).sum(2) / w.sum(2).clamp_min(1)
        elif self.c["agg"] == "max":
            z = (v * w).amax(2)                       # ReLU 뒤라 0 이상 → 빈 이웃은 0
        elif self.c["agg"] == "attn":
            kk, vv = self.kv(v).chunk(2, -1)
            a = (kk * self.q(xt)[:, None, None]).sum(-1) / kk.shape[-1] ** 0.5
            a = torch.softmax(a.masked_fill(m == 0, -1e9), -1)
            z = (a[..., None] * vv * w).sum(2)
        else:
            raise ValueError(self.c["agg"])
        z = z.flatten(1)
        return torch.cat([z, torch.log1p(cnt) / 3.0], 1) if self.c["count"] else z


class Lab(nn.Module):
    """[대상 거래 특성, 이웃 표현] → 공용 헤드. enc 와 head 만 바뀐다."""

    def __init__(self, d_t, d_e, c, graph=None):
        super().__init__()
        self.c = c
        z = 0
        if c["enc"] == "pna":                         # 기존 pna_pyg 와 같은 층. graph = (학습 마지막 날의 메시지 간선, 계좌 수)
            from .pyg_models import build_gnn
            self.g = build_gnn("pna_pyg", d_e + 1, 1, {"hidden": c["hidden"], "layers": c["layers"], "pna": PNA}, *graph)
            del self.g.cls
            z = 2 * c["hidden"]
        elif c["enc"] == "gine":
            from ..models.snapshot_gnn import EdgeGNN
            self.g = EdgeGNN(d_e + 1, 1, c["hidden"], c["layers"])
            del self.g.cls
            if c["gine_aggr"] != "sum":
                from torch_geometric.nn.aggr import MeanAggregation
                for l in (*self.g.fwd, *self.g.rev):
                    l.aggr, l.aggr_module = "mean", MeanAggregation()
            z = 2 * c["hidden"]
        elif c["enc"] == "nbr":
            self.g = NbrEncoder(d_e, d_t, c)
            z = self.g.out_dim

        def head(d):
            if c["head"] == "gnn":                     # 기존 EdgeGNN 헤드와 같은 모양
                return nn.Sequential(nn.Linear(d, c["hidden"]), nn.ReLU(), nn.Dropout(c["dropout"]), nn.Linear(c["hidden"], 1))
            return build_mlp(d, "resmlp", width=c["width"], blocks=c["blocks"], dropout=c["dropout"])
        self.late = c["fuse"] == "late" and z > 0
        self.f = head(d_t if self.late else d_t + z)
        self.f2 = head(z) if self.late else None

    def forward(self, xt, z=None):
        if z is None:
            return self.f(xt).squeeze(1)
        return (self.f(xt) + self.f2(z)).squeeze(1) if self.late else self.f(torch.cat([xt, z], 1)).squeeze(1)


class Feeder:
    """대상 거래 번호 → 이웃 표현 입력. GINE 은 전날까지의 전체 그래프, nbr 는 이웃 번호 표."""

    def __init__(self, D, c, xe, nbrs, dev, seed):
        self.c, self.dev, self.xe = c, dev, xe
        if c["enc"] in GRAPH:
            n = len(D.day)
            nodes, inv = np.unique(np.concatenate([D.src, D.dst]), return_inverse=True)
            self.n_nodes, self.day = len(nodes), D.day
            self.s, self.d = torch.from_numpy(inv[:n]).to(dev), torch.from_numpy(inv[n:]).to(dev)
            self.x0, self._g = torch.ones(len(nodes), 1, device=dev), {}
        elif c["enc"] == "nbr":
            self.nb = [(torch.from_numpy(i).to(dev), torch.from_numpy(n.astype(np.float32)).to(dev), torch.from_numpy(p).to(dev)) for i, n, p in nbrs]
            tq = D.day * 1440 if c["cutoff"] == "day" else D.t
            self.t, self.tq = torch.from_numpy(D.t.astype(np.float32)).to(dev), torch.from_numpy(tq.astype(np.float32)).to(dev)
            if c["shuffle_nbr"]:        # 대조: 같은 날의 다른 거래가 가진 이웃을 통째로 준다
                rng, p = np.random.default_rng(1000 + seed), np.arange(len(D.day))
                for d in np.unique(D.day):
                    i = np.flatnonzero(D.day == d)
                    p[i] = rng.permutation(i)
                self.perm = torch.from_numpy(p).to(dev)

    def graph(self, d):
        if d not in self._g:
            ix = np.flatnonzero(self.day < d)
            i = torch.from_numpy(ix).to(self.dev)
            dt = torch.from_numpy((d - self.day[ix]).astype(np.float32)).to(self.dev)[:, None] / 10.0
            self._g[d] = (torch.stack([self.s[i], self.d[i]]), torch.cat([self.xe[i], dt], 1))
        return self._g[d]

    def z(self, model, idx, xt, day=None):
        if self.c["enc"] == "none":
            return None
        if self.c["enc"] in GRAPH:
            ei, ea = self.graph(day)
            h = model.g.embed(self.x0, ei, ea)
            return torch.cat([h[self.s[idx]], h[self.d[idx]]], 1)
        q = self.perm[idx] if self.c["shuffle_nbr"] else idx
        ix = torch.stack([a[q] for a, _, _ in self.nb], 1).long()
        m = (ix >= 0).float()
        j = ix.clamp_min(0)
        dt = (self.tq[q][:, None, None] - self.t[j]).clamp_min(0) * m
        return model.g(xt, (self.xe[j], dt, torch.stack([p[q] for _, _, p in self.nb], 1).float(), m,
                            torch.stack([n[q] for _, n, _ in self.nb], 1)))


# ---------------------------------------------------------------------------- 학습
def _batches(tr, y, day, c, gen):
    """갱신마다 대상 거래 번호 하나. GINE 은 하루 단위 그래프라 한 배치를 같은 날에서 뽑는다."""
    by = {d: tr[day[tr] == d] for d in np.unique(day[tr])} if c["enc"] in GRAPH else {None: tr}
    while True:
        plan = []
        for d, ix in by.items():
            p = ix[gen.permutation(len(ix))]
            b = c["batch"] or len(p)
            plan += [(d, p[i:i + b]) for i in range(0, len(p), b)]
        for k in gen.permutation(len(plan)):
            d, ix = plan[k]
            if c["pos_per_batch"]:
                pos = by[d][y[by[d]] == 1]
                ix = np.concatenate([ix, gen.choice(pos, c["pos_per_batch"])])
            yield d, ix


def run_lgbm(D: Bank070, c: dict, y, tr, va, seed: int):
    """같은 겹 · 같은 열의 LightGBM 기준선. 나무 수를 미리 정해 두고 조기 종료를 쓰지 않는다(원값 입력, 결측 그대로)."""
    import lightgbm as lgb
    ix = [D.cols.index(n) for n in D.feature_names(c["target"]) if n not in c["drop"]]
    m = lgb.LGBMClassifier(random_state=seed, verbose=-1, n_jobs=4, deterministic=True, force_row_wise=True, **c["lgbm"])
    m.fit(D.X[np.ix_(tr, ix)], y[tr])
    n = m.n_estimators_
    hist = [{"step": k, "loss": None, "val_ap": ap_auc(y[va], m.predict(D.X[np.ix_(va, ix)], raw_score=True, num_iteration=k))["average_precision"]}
            for k in range(max(1, n // 20), n + 1, max(1, n // 20))]
    return m.predict(D.X[np.ix_(va, ix)], raw_score=True), m.predict(D.X[np.ix_(tr, ix)], raw_score=True), hist


def run_fold(D: Bank070, cfg: dict, val_day: int, seed: int, dev, nbr_cache: dict | None = None, diag: bool = False, hook=None):
    """한 겹 학습. 반환: 요약, 검증일 점수(마지막 구간 평균 로짓). hook(model, F, Xt) 은 학습이 끝난 모델을 넘겨받는다."""
    c = {**BASE, **cfg}
    bad = set(cfg) - set(BASE)
    if bad:
        raise KeyError(f"모르는 설정 {bad}")
    trd = FOLDS[val_day]
    t0 = time.perf_counter()
    if c["hist"] != "minute":                # 대상 거래의 이력 · 관계 특성을 전날까지로 제한
        D = {"day": day_history}[c["hist"]](D)
    y = D.y.copy()
    if c["permute"]:
        rng = np.random.default_rng(seed)
        for d in (*trd, val_day):
            i = np.flatnonzero(D.day == d)
            y[i] = y[rng.permutation(i)]
    mark = None
    if c["relinj"]:                       # 시험 과제: 실제 라벨을 버리고, 이웃 거래의 표식으로만 풀리는 라벨을 쓴다(날짜별 양성 수 × relinj)
        from .train import relational_task
        y, mark, _ = relational_task(D, {"pos_multiple": c["relinj"]}, seed)
    tr, va = np.flatnonzero(np.isin(D.day, trd)), np.flatnonzero(D.day == val_day)

    def result(s, st, hist, n_params):
        ap = [h["val_ap"] for h in hist]
        return ({"val_day": val_day, "seed": seed, "n_pos_val": int(y[va].sum()), "ap": ap_auc(y[va], s)["average_precision"],
                 "ap_last": ap[-1], "ap_best": max(ap), "best_step": hist[int(np.argmax(ap))]["step"],
                 "train_ap": ap_auc(y[tr], st)["average_precision"], "sec": round(time.perf_counter() - t0, 1), "n_params": n_params},
                {"tx_id": D.tx_id[va], "y": y[va], "score": s}, hist)

    if c["lgbm"]:
        s, st, hist = run_lgbm(D, c, y, tr, va, seed)
        return result(s, st, hist, None)
    Xt = torch.from_numpy(fold_matrix(D, c["target"], trd, c["drop"], c["xform"])).to(dev)
    xe = torch.from_numpy(fold_matrix(D, c["edge"], trd, c["drop"], c["xform"])).to(dev) if c["enc"] != "none" else None
    if mark is not None and xe is not None:      # 표식은 이웃 거래 특성에만 있고 대상 거래 입력에는 없다
        xe = torch.cat([xe, torch.from_numpy(mark)[:, None].to(dev)], 1)
    nb = None
    if c["enc"] == "nbr":
        key = (c["k"], c["cutoff"])
        nbr_cache = {} if nbr_cache is None else nbr_cache
        if key not in nbr_cache:
            nbr_cache[key] = neighbors(D, *key)
        nb = nbr_cache[key]
    F = Feeder(D, c, xe, nb, dev, seed)
    torch.manual_seed(seed)
    if torch.device(dev).type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = Lab(Xt.shape[1], 0 if xe is None else xe.shape[1], c, (F.graph(max(trd))[0], F.n_nodes) if c["enc"] == "pna" else None).to(dev)
    opt = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[c["opt"]](
        model.parameters(), lr=c["lr"], **({"weight_decay": c["wd"]} if c["opt"] == "adamw" else {}))
    npos = int(y[tr].sum())
    pw = (len(tr) - npos) / npos if c["pos_weight"] == "ratio" else c["pos_weight"]
    loss = "weighted_bce" if pw and c["loss"] == "bce" else c["loss"]
    yt = torch.from_numpy(np.maximum(y, 0).astype(np.float32)).to(dev)
    gen = np.random.default_rng(10_000 + seed)
    every, hist, keep = max(1, c["steps"] // c["n_eval"]), [], []

    @torch.no_grad()
    def predict(ix):
        model.eval()
        out = np.empty(len(ix))
        for d in np.unique(D.day[ix]):
            w = np.flatnonzero(D.day[ix] == d)
            if c["enc"] in GRAPH:
                i = torch.from_numpy(ix[w]).to(dev)
                out[w] = model(Xt[i], F.z(model, i, Xt[i], int(d))).double().cpu().numpy()
            else:
                for a in range(0, len(w), 16384):
                    i = torch.from_numpy(ix[w[a:a + 16384]]).to(dev)
                    out[w[a:a + 16384]] = model(Xt[i], F.z(model, i, Xt[i])).double().cpu().numpy()
        return out

    tot, seen = torch.zeros((), device=dev), 0
    for step, (d, ix) in enumerate(_batches(tr, y, D.day, c, gen), 1):
        model.train()
        i = torch.from_numpy(ix).to(dev)
        lg = model(Xt[i], F.z(model, i, Xt[i], None if d is None else int(d)))
        l = torch_loss(loss, lg, yt[i], pos_weight=pw)
        opt.zero_grad(set_to_none=True)
        l.backward()
        if c["clip"]:
            nn.utils.clip_grad_norm_(model.parameters(), c["clip"])
        opt.step()
        tot += l.detach()
        seen += 1
        if step % every == 0 or step == c["steps"]:
            s = predict(va)
            if not np.isfinite(s).all():
                raise FloatingPointError("점수에 NaN/inf")
            h = {"step": step, "loss": float(tot) / seen, "val_ap": ap_auc(y[va], s)["average_precision"]}
            if diag:
                st = predict(tr)
                p = y[tr] == 1
                h.update(train_ap=ap_auc(y[tr], st)["average_precision"], nll_pos=float(np.logaddexp(0, -st[p]).mean()),
                         nll_neg=float(np.logaddexp(0, st[~p]).mean()))
            hist.append(h)
            tot, seen = torch.zeros((), device=dev), 0
            if step > c["steps"] * (1 - c["tail"]):
                keep.append(s)
        if step >= c["steps"]:
            break
    if hook is not None:
        model.eval()
        hook(model, F, Xt)
    return result(np.mean(keep, 0), predict(tr), hist, sum(p.numel() for p in model.parameters()))
