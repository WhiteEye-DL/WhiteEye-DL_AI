"""개별(A) 학습 — 전종문 님 전체 은행 통합(P) 코드를 고치지 않고 불러와, 학습 거래만 한 은행 시야(view == 은행)로 줄인다.

  python -u run_single_bank.py --study <study 폴더> --raw HI-Small_Trans.csv --group-train eval_train.parquet --group-val eval_val.parquet \
      --pooled-cache <통합 캐시 폴더. 없으면 빼기> --local /content/wk_single --output <Drive 결과 폴더> --banks 012 001 070 --seeds 42 43 44
- 입력: 통합 캐시에서 그 은행 행만 잘라 쓴다. 표준화 · 어휘 · 계좌 번호 · 이웃 표본이 통합과 비트까지 같다. 캐시가 없으면 같은 규칙(전체 은행 9/2~5 로 적합)으로 만들되
  전체 특성 행렬을 디스크에 쓰지 않고 고른 은행 행만 남긴다.
- 다른 점은 학습 행, 그 행으로 다시 센 양성 가중치, 9/6 선택 기준이 그 은행 하나라는 것뿐이다.
- 조건: A_lightgbm | A_gine_e4 = 통합과 같은 4 에폭(작성자 fit 그대로) | 통합과 갱신 수를 맞춘 학습 하나에서 A_gine_u4 = 통합과 같은 간격 네 시점 · 같은 중단 규칙,
  A_gine_ubest = 촘촘한 시점 가운데 9/6 최고.
- 여러 곳에서 나눠 돌리기: --skip 012:42 로 끝난 것을 빼고 --shard 0/2 · 1/2 로 나눈다. 입력이 같은지는 --hashes 로 적고 --check-hashes 로 맞춘다.
- --summary-only 는 학습하지 않고 저장된 결과로 표만 다시 만든다.
- 저장 형식은 통합과 같다(results_by_bank_and_seed.csv, <모델>/<은행>/pred_{dev,compare}.parquet). 추가 지표(K 50 · 100, 신규 안 AP)는 results_extra.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import polars as pl

BANKS = ("001", "012", "070")
MODELS = ("lightgbm", "gine_e4", "gine_match")
SAVE_SEC = 120                              # 갱신 맞춤 학습의 중간 저장 간격


# ---------------------------------------------------------------------------- 입력
def pooled_folder(path):
    """통합 캐시 폴더(manifest.json 이 있는 곳). 바로 아래 한 단계까지 찾는다."""
    if path is None:
        return None
    hit = [p.parent for p in [path / "manifest.json", *sorted(path.glob("*/manifest.json"))] if p.is_file()]
    if len(hit) != 1:
        raise SystemExit(f"{path}: 통합 캐시(manifest.json)가 {len(hit)}개. 폴더를 정확히 지정하거나 --pooled-cache 를 빼면 새로 만든다.")
    return hit[0]


def scaled_rows(edges, arrays, n_nodes, keep, D):
    """작성자 write_features 와 같은 열 · 같은 표준화(전체 은행 9/2~5 로 적합). keep 행만 남겨 큰 행렬을 만들지 않는다."""
    train = (arrays["day"] >= 1) & (arrays["day"] <= 4)
    out, spec = np.empty((len(keep), D.FEATURE_COUNT), np.float32), {}

    def put(j, name, raw, binary=False, gap=False):
        if binary:
            out[:, j], spec[j] = np.asarray(raw)[keep], {"name": name, "transform": "identity"}
            return
        v = np.log1p(raw)
        ref = v[train]
        if gap:
            ref = ref[ref > 0]
        center = float(ref.mean()) if len(ref) else 0.
        scale = (float(ref.std()) or 1.) if len(ref) else 1.
        out[:, j] = (v[keep] - center) / scale
        if gap:
            out[raw[keep] == 0, j] = 0
        spec[j] = {"name": name, "transform": "log1p_zscore", "mean": center, "std": scale}

    for j, name in enumerate(D.AMOUNTS):
        raw = edges[name].to_numpy()
        if not np.isfinite(raw).all() or (raw < 0).any():
            raise ValueError(name)
        put(j, name, raw)
    angle = arrays["t"] % D.MINUTES_IN_DAY * (2 * np.pi / D.MINUTES_IN_DAY)
    for j, (name, v) in enumerate((("sin_time", np.sin(angle)), ("cos_time", np.cos(angle)), ("local_source", edges["view"] == edges["from_code"]),
                                   ("local_target", edges["view"] == edges["to_code"]), ("same_bank", edges["from_code"] == edges["to_code"]),
                                   ("cross_currency", edges["payment_currency"] != edges["receiving_currency"])), 2):
        put(j, name, v, binary=True)
    at = {"history": 8, "relation": 44}
    for block, name, raw, binary in D.feature_columns(edges, arrays, n_nodes):
        put(at[block], name, raw, binary, name.endswith("_gap_minutes"))
        at[block] += 1
    if at != {"history": 44, "relation": 52} or not np.isfinite(out).all():
        raise ValueError("특성 수 또는 값이 예상과 다름")
    return out, [spec[j] for j in range(D.FEATURE_COUNT)]


def slice_view(a, manifest, bank, out, features=None, kept=None):
    """통합 배열 a 에서 한 은행의 행 · 이웃 색인만 남긴다. 계좌 번호는 통합 그대로 두어 이웃 표본이 같다."""
    code = manifest["target_codes"][bank]
    view, day = np.asarray(a["view"]), np.asarray(a["day"])
    rows = np.flatnonzero(view == code)
    n_nodes, span = len(a["node_bank"]), 9 * 1440
    x = {k: np.asarray(a[k])[rows] for k in ("t", "day", "tx_id", "view", "src", "dst", "y", "weight", "category")}
    x["features"] = np.asarray(a["features"][rows]) if features is None else features[np.searchsorted(kept, rows)]
    for k in ("local_node", "node_bank"):
        x[k] = np.asarray(a[k])
    for d in (0, 1):
        order, keys = np.asarray(a[f"edge_order_{d}"]), np.asarray(a[f"edge_keys_{d}"])
        m = view[order] == code
        x[f"edge_order_{d}"] = np.searchsorted(rows, order[m]).astype(np.int32)
        x[f"edge_keys_{d}"] = keys[m]
        x[f"edge_ptr_{d}"] = np.r_[0, np.bincount(keys[m] // span, minlength=n_nodes).cumsum()].astype(np.int32)
        pairs = np.asarray(a[f"pair_keys_{d}"])
        pairs = pairs[x["node_bank"][pairs // span] == code]
        x[f"pair_keys_{d}"] = pairs
        x[f"pair_ptr_{d}"] = np.r_[0, np.bincount(pairs // span, minlength=n_nodes).cumsum()].astype(np.int32)
    fit = (x["day"] >= 1) & (x["day"] <= 4)
    m = {**manifest, "target_codes": {bank: code}, "pooled_audit": manifest["audit"], "pooled_train_rows_by_day": {str(d): int((day == d).sum()) for d in range(1, 5)},
         "audit": {"train_banks": 1, "train_views": int(fit.sum()), "train_unique": int(fit.sum()), "train_positive_unique": int(x["y"][fit].sum()),
                   "by_target": {bank: {"dev": int((x["day"] == 5).sum()), "compare": int((x["day"] >= 6).sum())}}}}
    out.mkdir(parents=True, exist_ok=True)
    for k, v in x.items():
        np.save(out / f"{k}.npy", v, allow_pickle=False)
    return m, x


def new_bundle(raw, bank, tx_id, D):
    """신규 = 은행 · 계좌 · 금액 · 통화 · 지급 방식이 모두 같은 거래가 이전 날짜(9/1부터)에 없음. 담당 B 정의와 같다."""
    key = ["from_bank", "from_account", "to_bank", "to_account", "amount_received", "receiving_currency", "amount_paid", "payment_currency", "payment_format"]
    day = pl.col("timestamp").str.slice(0, 10)
    d = (pl.scan_csv(raw, schema=D.RAW_SCHEMA, has_header=False, skip_rows=1, row_index_name="tx_id")
         .filter(((pl.col("from_bank") == bank) | (pl.col("to_bank") == bank)) & day.is_between(pl.lit("2022/09/01"), pl.lit("2022/09/08")))
         .select("tx_id", day.alias("d"), *key).collect())
    d = d.with_columns((pl.col("d") == pl.col("d").min().over(key)).alias("new"))
    j = pl.DataFrame({"tx_id": np.asarray(tx_id).astype(np.uint32)}).join(d.select("tx_id", "new"), on="tx_id", how="left", maintain_order="left")
    if j["new"].null_count():
        raise ValueError("원본에서 못 찾은 거래가 있음")
    return j["new"].to_numpy()


def build_pooled(args, banks, D, S):
    """통합 캐시가 없을 때: 작성자 prepare 와 같은 배열을 메모리에 만든다. 특성은 고른 은행 행만."""
    study = {"raw": S.checksum(args.raw), "group_train": S.checksum(args.group_train), "group_val": S.checksum(args.group_val), "schema": 1,
             "source": S.checksum(Path(D.__file__)), "targets": list(BANKS)}
    edges, codes, vocab, expected = D.chronological_views(args.raw, BANKS)
    target = {b: codes[b] for b in BANKS}
    D.assert_candidates(edges, {"dev": args.group_train, "compare": args.group_val}, target, expected)
    del expected
    ends, local_node, node_bank = D.node_ids(edges, len(codes))
    a = {k: edges[k].to_numpy() for k in ("t", "day", "tx_id", "view")}
    a.update(src=ends[:, 0], dst=ends[:, 1], y=edges["is_laundering"].to_numpy(), local_node=local_node, node_bank=node_bank,
             weight=np.where(edges["from_code"] == edges["to_code"], 1., .5).astype(np.float32),
             category=edges.select([pl.col(n).replace_strict(dict(zip(v, range(1, len(v) + 1))), default=0, return_dtype=pl.Int16).alias(n)
                                    for n, v in vocab.items()]).to_numpy())
    kept = np.flatnonzero(np.isin(a["view"], [target[b] for b in banks]))
    feats, spec = scaled_rows(edges, a, len(node_bank), kept, D)
    del edges
    tmp = args.local / "index_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    D.write_index(a, len(node_bank), tmp)
    a.update({p.stem: np.load(p, allow_pickle=False) for p in tmp.glob("*.npy")})
    shutil.rmtree(tmp)
    fit = (a["day"] >= 1) & (a["day"] <= 4)
    audit = {"train_banks": int(np.unique(a["view"][fit]).size), "train_views": int(fit.sum()), "train_unique": int(a["weight"][fit].sum()),
             "train_positive_unique": int(a["weight"][fit & (a["y"] == 1)].sum())}
    return a, {**study, "data_id": S.identity(study)[:16], "vocabulary": vocab, "target_codes": target, "features": spec, "audit": audit}, feats, kept


def build_views(args, banks, D, S):
    """은행별 작은 입력 폴더를 만든다(끝난 것은 건너뜀). 돌려주는 값: {은행: 폴더}."""
    out, keep_drive = {b: args.local / "views" / b for b in banks}, args.output / "cache"
    for b in banks:
        if not (out[b] / "manifest.json").is_file() and (keep_drive / b / "manifest.json").is_file():
            shutil.copytree(keep_drive / b, out[b], dirs_exist_ok=True)
    todo = [b for b in banks if not (out[b] / "manifest.json").is_file()]
    if not todo:
        return out
    t0, src = time.time(), pooled_folder(args.pooled_cache)
    if src is None:
        a, manifest, feats, kept = build_pooled(args, banks, D, S)
    else:
        manifest, feats, kept = S.read_json(src / "manifest.json"), None, None
        if manifest["source"] != S.checksum(Path(D.__file__)):
            raise SystemExit("통합 캐시를 만든 data.py 가 지금 코드와 다름")
        a = {p.stem: np.load(p, mmap_mode="r", allow_pickle=False) for p in src.glob("*.npy")}
    for b in todo:
        m, x = slice_view(a, manifest, b, out[b], feats, kept)
        is_new = new_bundle(args.raw, b, x["tx_id"], D)
        np.save(out[b] / "is_new.npy", is_new, allow_pickle=False)
        ach = m["vocabulary"]["payment_format"].index("ACH") + 1
        np.save(out[b] / "is_ach.npy", x["category"][:, 2] == ach, allow_pickle=False)
        m["input_from"] = "rebuilt" if src is None else "pooled_cache"
        shutil.copytree(out[b], keep_drive / b, dirs_exist_ok=True)
        for folder in (keep_drive / b, out[b]):                 # manifest 를 마지막에 써서 완성 표시로 쓴다
            S.save_json(folder / "manifest.json", m)
        n = {p: (int(is_new[q].sum()), int((is_new & (x["y"] == 1))[q].sum()), int(x["y"][q].sum())) for p, q in (("9/6", x["day"] == 5), ("9/7~8", x["day"] >= 6))}
        print(f"{b}: 학습 {m['audit']['train_views']:,}건 양성 {m['audit']['train_positive_unique']} | 신규(건수, 양성, 전체 양성) {n}", flush=True)
    try:
        import resource
        peak = f", 최대 RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f}GB"
    except ImportError:                                         # Windows
        peak = ""
    print(f"입력 준비 {(time.time() - t0) / 60:.1f}분 ({'새로 만듦' if src is None else '통합 캐시에서 잘라 냄'}{peak})", flush=True)
    return out


def fingerprint(views, S):
    """은행별 입력 배열의 지문. 정수 · 참거짓 배열은 해시로, 실수 배열은 해시와 열 합계로 남긴다(플랫폼마다 마지막 자리가 다를 수 있음)."""
    out = {}
    for b, d in views.items():
        m, out[b] = S.read_json(d / "manifest.json"), {"arrays": {}}
        out[b].update(data_id=m["data_id"], scaler=[[c.get("mean"), c.get("std")] for c in m["features"]])
        for p in sorted(d.glob("*.npy")):
            x = np.load(p, allow_pickle=False)
            h = {"sha256": hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(), "shape": list(x.shape), "dtype": str(x.dtype)}
            if x.dtype.kind == "f":
                z = x.astype(np.float64).reshape(len(x), -1)
                h |= {"sum": z.sum(0).tolist(), "abs": np.abs(z).sum(0).tolist()}
            out[b]["arrays"][p.stem] = h
    return out


def same_inputs(got, want):
    """다른 점 목록. 비어 있으면 같은 입력. 실수 배열은 열 합계가 절대값 합의 100만분의 1 안이면 같은 것으로 본다."""
    bad, near = [], []
    for b in got:
        if b not in want:
            bad.append(f"{b}: 기준 지문이 없음")
            continue
        g, w = got[b], want[b]
        if g["data_id"] != w["data_id"]:
            bad.append(f"{b}: data_id {g['data_id']} ≠ {w['data_id']}")
        if set(g["arrays"]) != set(w["arrays"]):
            bad.append(f"{b}: 배열 이름이 다름")
        for k in set(g["arrays"]) & set(w["arrays"]):
            x, y = g["arrays"][k], w["arrays"][k]
            if x["sha256"] == y["sha256"] and x["shape"] == y["shape"] and x["dtype"] == y["dtype"]:
                continue
            ok = "sum" in x and "sum" in y and x["shape"] == y["shape"] and (np.abs(np.subtract(x["sum"], y["sum"])) <= 1e-6 * np.asarray(y["abs"]) + 1e-9).all() \
                and (np.abs(np.subtract(x["abs"], y["abs"])) <= 1e-6 * np.asarray(y["abs"]) + 1e-9).all()
            (near if ok else bad).append(f"{b}: {k}")
    return bad, near


# ---------------------------------------------------------------------------- 학습
def updates_per_epoch(rows_by_day, batch):
    return sum(-(-int(n) // batch) for n in rows_by_day.values())


def grid(own, pooled, epochs):
    """9/6 을 채점할 갱신 시점. 개별 에폭 끝 · 통합 에폭 끝과 같은 갱신 · 그 사이."""
    total = pooled * epochs
    p = {own * i for i in range(1, epochs + 1)} | {pooled * i for i in range(1, epochs + 1)} | {500, 1000, 1500, *range(2000, total, 2000)}
    return sorted(x for x in p if x <= total)


def pick_like_author(points, keys):
    """작성자 fit 과 같은 규칙: 에폭마다 (AP, 동점 기대 재현율)가 나아질 때만 갱신, 두 번 연속 못 나아지면 멈춤."""
    best, key = 0, [-1., -1.]
    for i, p in enumerate(points, 1):
        if (i - 1) - best >= 2:
            break
        if keys[p] > key:
            best, key = i, keys[p]
    return points[best - 1]


def fit_matched(net, folder, total, points, four, R, S, torch):
    """작성자 학습 단계를 그대로 되풀이하되 에폭 수 대신 갱신 수로 끝낸다. 배치 순서 · 드롭아웃 시드도 작성자 식과 같다."""
    from torch.nn import functional as F
    done = folder / "training.json"
    if not done.is_file():
        args, data = net.args, net.data
        opt = torch.optim.AdamW(net.model.parameters(), lr=.0008, weight_decay=1e-4)
        ck = S.torch_progress(folder / "checkpoint")
        st = ck.restore()
        if st is None:
            st = {"update": 0, "epoch": 0, "step": 0, "history": [], "states": {}, "best": {}, "best_update": 0, "key": [-1., -1.], "seconds": 0., "loss": [0., 0]}
        else:
            net.model.load_state_dict(st["model"])
            opt.load_state_dict(st["optimizer"])
            print(f"{folder}: 갱신 {st['update']}부터 이어 감", flush=True)
        t = time.monotonic()
        tr, bank = data.manifest["audit"], next(iter(data.targets))
        pw = min(64., np.sqrt((tr["train_unique"] - tr["train_positive_unique"]) / tr["train_positive_unique"]))

        def snap():
            return {k: v.detach().cpu().clone() for k, v in net.model.state_dict().items()}

        def save():
            nonlocal t
            st["seconds"] += time.monotonic() - t
            t = time.monotonic()
            ck.save({**st, "model": net.model.state_dict(), "optimizer": opt.state_dict()})

        while st["update"] < total:
            net.model.train()
            for step, (day, rows) in enumerate(net.batches(st["epoch"])):
                if step < st["step"]:
                    continue
                torch.manual_seed(net.seed + 1_000_003 * st["epoch"] + step)
                y = torch.as_tensor(data.a["y"][rows], device=net.device, dtype=torch.float32)
                w = torch.as_tensor(data.a["weight"][rows], device=net.device)
                loss = F.binary_cross_entropy_with_logits(net.forward(rows, day), y, reduction="none")
                loss = (loss * w * (1 + (pw - 1) * y)).sum() / w.sum()
                value = float(loss.detach())
                if not np.isfinite(value):
                    raise RuntimeError("손실이 유한하지 않음")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.model.parameters(), max_norm=5.)
                opt.step()
                u = st["update"] + 1
                st.update(update=u, step=step + 1, loss=[st["loss"][0] + value, st["loss"][1] + 1])
                if u in points:
                    key = R.validation(data, net.predict, args.k)
                    net.model.train()
                    if key > st["key"]:
                        st.update(key=key, best=snap(), best_update=u)
                    if u in four:
                        st["states"][str(u)] = snap()
                    st["history"].append({"update": u, "validation": key, "train_loss": st["loss"][0] / st["loss"][1]})
                    st["loss"] = [0., 0]
                    print(f"{bank} s{net.seed} 갱신 {u}/{total} 9/6 AP {key[0]:.4f} ({(st['seconds'] + time.monotonic() - t) / 60:.1f}분)", flush=True)
                if u >= total:
                    break
                if time.monotonic() - t >= SAVE_SEC:
                    save()
            else:
                st.update(epoch=st["epoch"] + 1, step=0)
        save()
        u4 = pick_like_author(four, {h["update"]: h["validation"] for h in st["history"]})
        S.atomic(folder / "best_ubest.pt", lambda p: torch.save(st["best"], p))
        S.atomic(folder / "best_u4.pt", lambda p: torch.save(st["states"][str(u4)], p))
        S.save_json(done, {"seconds": st["seconds"], "total": total, "u4_update": u4, "ubest_update": st["best_update"], "history": st["history"],
                           "positive_weight": float(pw), "passes": total / updates_per_epoch({d: len(r) for d, r in data.train_by_day.items()}, args.batch)})

    def load(name):
        net.model.load_state_dict(torch.load(folder / f"best_{name}.pt", map_location="cpu", weights_only=True))
        return net.predict
    return load


# ---------------------------------------------------------------------------- 지표
def extra(data, rows, score, E):
    """K 50 · 100 · 500 발견(거래 번호 순 동점 = 통합과 같은 규칙, 동점 추첨 기댓값도 함께)과 신규 거래 안 AP."""
    from sklearn.metrics import average_precision_score as ap
    y, tx, day, new, ach = (np.asarray(data.a[k])[rows] for k in ("y", "tx_id", "day", "is_new", "is_ach"))
    r = {"AP": float(ap(y, score)), "rows": len(rows), "positives": int(y.sum()), "base_rate": float(y.mean())}
    for k in (50, 100, 500):
        r[f"found_{k}"] = int(y[E.selected_mask(score, tx, day, k)].sum())
        r[f"tie_expected_{k}"] = E.tie_sensitivity(y, score, day, k)["expected_hits"]
    for name, m in (("new", new), ("new_ach", new & ach), ("repeat", ~new)):
        r[f"rows_{name}"], r[f"positives_{name}"] = int(m.sum()), int(y[m].sum())
        r[f"AP_{name}"] = float(ap(y[m], score[m])) if 0 < y[m].sum() < m.sum() else None
        r[f"base_rate_{name}"] = float(y[m].mean()) if m.any() else None
    return r


def write_extra(views, output, pooled_runs, D, E, S):
    """저장된 점수로 추가 지표를 만든다. 통합(P) 점수 폴더를 주면 같은 자로 잰다."""
    out = []
    for bank, folder in views.items():
        data = D.BankViews(folder)
        rows_of = data.targets[bank]
        for split, rows in rows_of.items():
            new, ach = np.asarray(data.a["is_new"])[rows], np.asarray(data.a["is_ach"])[rows]
            for name, s in (("rule_new", new * 1.), ("rule_new_ach", (new & ach) * 1.)):
                out.append({"group": "rule", "model": name, "seed": 0, "bank": bank, "split": split, **extra(data, rows, s, E)})
        files = [("A", p) for p in sorted(output.glob(f"runs/A_{bank}_*/seed_*/*/{bank}/pred_*.parquet"))]
        files += [("P", p) for d in pooled_runs for p in sorted(Path(d).rglob(f"seed_*/*/{bank}/pred_*.parquet"))]
        for group, p in files:
            split = p.stem.removeprefix("pred_")
            rows, f = rows_of[split], pl.read_parquet(p).sort("tx_id")
            tx = np.asarray(data.a["tx_id"])[rows]
            if not np.array_equal(f["tx_id"].to_numpy(), np.sort(tx)):
                raise ValueError(f"{p}: 평가 거래가 다름")
            score = f["score"].to_numpy()[np.searchsorted(f["tx_id"].to_numpy(), tx)]
            out.append({"group": group, "model": p.parents[1].name, "seed": int(p.parents[2].name.split("_")[1]), "bank": bank, "split": split, **extra(data, rows, score, E)})
    t = pl.DataFrame(out, infer_schema_length=None).sort("split", "bank", "group", "model", "seed")
    S.atomic(output / "results_extra.csv", t.write_csv)
    return t


def merge_results(output, S):
    files = sorted(output.glob("runs/A_*/seed_*/*/results.csv"))
    t = pl.concat([pl.read_csv(f, schema_overrides={"bank": pl.String}) for f in files], how="vertical_relaxed").sort("split", "bank", "seed", "model")
    if t.select("model", "seed", "bank", "split").is_duplicated().any():
        raise SystemExit(f"{output}: 같은 모델 · 시드 · 은행의 결과가 둘 이상(설정이 다른 실행이 한 폴더에 있음). 설정마다 --output 을 나눈다")
    S.atomic(output / "results_by_bank_and_seed.csv", t.write_csv)
    return t


def compare(output, pooled_csv, S):
    """같은 은행 · 시드끼리 짝지은 통합(P) − 개별(A) AP. 은행별 요약에는 실행 전에 정한 기준(평균 0.05 이상 · 모든 시드 같은 방향 · 시드 3개)을 적용한다."""
    def read(f):
        return pl.read_csv(f, schema_overrides={"bank": pl.String}).select("model", "seed", "bank", "split", "AP")
    key = ["model", "seed", "bank", "split"]
    p = pl.concat([read(f) for f in pooled_csv]).unique()
    if p.select(key).is_duplicated().any():
        raise SystemExit("통합 결과표 사이에 같은 모델 · 시드인데 AP 가 다른 행이 있음. 어느 실행을 쓸지 하나만 준다")
    pair = pl.DataFrame({"model": ["A_lightgbm", "A_gine_e4", "A_gine_u4", "A_gine_ubest"], "pooled": ["lightgbm", "gine", "gine", "gine"]})
    t = (read(output / "results_by_bank_and_seed.csv").join(pair, on="model").join(p.rename({"model": "pooled", "AP": "AP_P"}), on=["pooled", "seed", "bank", "split"])
         .with_columns((pl.col("AP_P") - pl.col("AP")).alias("P_minus_A")).sort("split", "bank", "model", "seed"))
    S.atomic(output / "compare_P_A.csv", t.write_csv)
    d = pl.col("P_minus_A")
    u = (t.group_by("split", "bank", "model", "pooled").agg(pl.len().alias("seeds"), pl.col("AP").mean().alias("A"), pl.col("AP_P").mean().alias("P"), d.mean().alias("diff"), d.min().alias("min"), d.max().alias("max"))
         .with_columns(pl.when(pl.col("seeds") < 3).then(pl.lit("미완")).when((pl.col("diff") >= .05) & (pl.col("min") > 0)).then(pl.lit("통합이 높음"))
                       .when((pl.col("diff") <= -.05) & (pl.col("max") < 0)).then(pl.lit("개별이 높음")).otherwise(pl.lit("판단하지 못함")).alias("verdict")).sort("split", "bank", "model"))
    S.atomic(output / "compare_P_A_summary.csv", u.write_csv)
    return u


# ---------------------------------------------------------------------------- 실행
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--study", type=Path, default=Path(__file__).resolve().parent)
    for n in ("raw", "group-train", "group-val", "local", "output"):
        p.add_argument(f"--{n}", type=Path, required=True)
    p.add_argument("--pooled-cache", type=Path, help="통합 실행의 cache/<번호> 또는 로컬 data/<번호> 폴더. 읽기만 한다")
    p.add_argument("--pooled-runs", type=Path, nargs="*", default=[], help="통합 점수(pred_*.parquet)가 있는 runs 폴더. 읽기만 한다")
    p.add_argument("--pooled-results", type=Path, nargs="*", default=[], help="통합 results_by_bank_and_seed.csv")
    p.add_argument("--banks", nargs="+", choices=BANKS, default=["012", "001", "070"])
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--summary-only", action="store_true", help="학습하지 않고 저장된 결과로 표와 비교만 만든다")
    p.add_argument("--skip", nargs="*", default=[], metavar="은행:시드", help="다른 곳에서 끝났거나 도는 것, 예: 012:42 012:43")
    p.add_argument("--shard", default="0/1", metavar="i/n", help="남은 것을 n 개로 나눈 i 번째만. GPU 여러 개에 나눌 때")
    p.add_argument("--tag", default="", help="상태 파일 이름에 붙일 글자(같은 --output 에 둘 이상 돌릴 때)")
    p.add_argument("--hashes", type=Path, help="입력 배열의 지문을 이 파일에 적는다")
    p.add_argument("--check-hashes", type=Path, help="다른 곳에서 적은 지문과 다르면 멈춘다")
    p.add_argument("--study-arg", nargs="*", default=[], metavar="이름=값", help="작성자 코드가 새로 요구하는 설정값(예: patience=3). 실행 지문에 들어간다")
    p.add_argument("--device", default="cuda")
    for n, v in (("batch", 512), ("epochs", 4), ("trees", 300), ("k", 500)):
        p.add_argument(f"--{n}", type=int, default=v)
    p.add_argument("--fanout", type=int, nargs=2, default=[12, 6])
    args = p.parse_args(argv)
    more = {k: json.loads(v) for k, v in (x.split("=", 1) for x in args.study_arg)}
    if set(more) & set(vars(args)):
        raise SystemExit(f"--study-arg 대신 전용 인자를 쓴다: {sorted(set(more) & set(vars(args)))}")
    for k, v in more.items():
        setattr(args, k, v)
    skip, (part, parts) = {tuple(x.split(":")) for x in args.skip}, map(int, args.shard.split("/"))
    if any(len(x) != 2 or x[0] not in BANKS or not x[1].isdigit() for x in skip) or not 0 <= part < parts:
        raise SystemExit("--skip 은 012:42, --shard 는 0/2 형식")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(args.study.resolve()))
    import torch
    from experiments.bank_detection import evaluation as E
    from experiments.bank_detection import storage as S
    from whiteeye_all_bank import data as D
    from whiteeye_all_bank import run as R
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if not (args.prepare_only or args.summary_only) and args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("GPU 가 없음")
    views = build_views(args, args.banks, D, S)
    if args.hashes:
        S.save_json(args.hashes, fingerprint(views, S))
    if args.check_hashes:
        bad, near = same_inputs(fingerprint(views, S), S.read_json(args.check_hashes))
        if bad:
            raise SystemExit(f"입력이 기준과 다름: {bad}")
        print("입력이 기준과 같음" + (f" (마지막 자리만 다른 실수 배열: {near})" if near else " (모든 배열이 비트까지)"), flush=True)
    if args.prepare_only:
        return 0
    device, fail, t00 = torch.device(args.device), [], time.time()
    todo = [(m, b, s) for m in MODELS if m in args.models for b in args.banks for s in args.seeds if (b, str(s)) not in skip][part::parts]      # 짧은 것부터 모든 은행
    if args.summary_only:
        todo = []
    for i, (m, b, s) in enumerate(todo, 1):
        t = time.time()
        try:
            data = D.BankViews(views[b])
            pooled = updates_per_epoch(data.manifest["pooled_train_rows_by_day"], args.batch)
            own = updates_per_epoch({d: len(r) for d, r in data.train_by_day.items()}, args.batch)
            conf = {"schema": 1, "bank": b, "data_id": data.manifest["data_id"], "source": R.source_id(), "batch": args.batch, "fanout": args.fanout, "epochs": args.epochs,
                    "trees": args.trees, "k": args.k, "updates_per_epoch_own": own, "updates_per_epoch_pooled": pooled, "train": data.manifest["audit"],
                    "pooled_train": {k: data.manifest["pooled_audit"][k] for k in ("train_banks", "train_views", "train_unique", "train_positive_unique")}, **({"study_arg": more} if more else {})}
            run = args.output / "runs" / f"A_{b}_{S.identity(conf)[:12]}"
            S.save_json(run / "config.json", conf)
            root, res = run / f"seed_{s}", []
            if m == "lightgbm":
                res.append(("A_lightgbm", R.train_lightgbm(data, root / "A_lightgbm", args, s)))
            else:
                net = R.GNN(data, "gine", args, s, device)
                if m == "gine_e4":
                    net.fit(root / "A_gine_e4")
                    res.append(("A_gine_e4", net.predict))
                else:
                    four = [pooled * j for j in range(1, args.epochs + 1)]
                    load = fit_matched(net, root / "gine_match", pooled * args.epochs, set(grid(own, pooled, args.epochs)), four, R, S, torch)
                    res += [("A_gine_u4", lambda r: load("u4")(r)), ("A_gine_ubest", lambda r: load("ubest")(r))]
            for name, predict in res:
                r = R.record(data, predict, root / name, args.k, s, name)
                S.atomic(root / name / "results.csv", pl.DataFrame(r).write_csv)
                c = next(x for x in r if x["split"] == "compare")
                print(f"[{i}/{len(todo)}] {b} s{s} {name}: 9/7~8 AP {c['AP']:.4f} F1 {c['F1']:.3f} 하루 {args.k}건에 {c['found']}/{c['positives']} ({(time.time() - t) / 60:.1f}분)", flush=True)
            merge_results(args.output, S)
        except Exception as e:                                  # 한 칸이 실패해도 다음 칸으로 간다
            traceback.print_exc()
            fail.append({"model": m, "bank": b, "seed": s, "error": f"{type(e).__name__}: {e}"})
        S.save_json(args.output / f"status{args.tag}.json", {"done": i, "of": len(todo), "last": [m, b, s], "failed": fail, "minutes": round((time.time() - t00) / 60, 1)})
    if args.summary_only:
        merge_results(args.output, S)
    write_extra(views, args.output, args.pooled_runs, D, E, S)
    if args.pooled_results and (args.output / "results_by_bank_and_seed.csv").is_file():
        with pl.Config(tbl_rows=60, tbl_cols=12, tbl_width_chars=160, float_precision=4, tbl_hide_dataframe_shape=True, tbl_formatting="ASCII_MARKDOWN"):
            print(compare(args.output, args.pooled_results, S), flush=True)
    print("SINGLE_BANK_DONE" if not fail else f"SINGLE_BANK_FAILED {json.dumps(fail, ensure_ascii=False)}", flush=True)
    return int(bool(fail))


if __name__ == "__main__":
    raise SystemExit(main())
