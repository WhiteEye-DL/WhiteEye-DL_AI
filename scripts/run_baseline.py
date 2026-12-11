"""기준 모델 · 손실 비교 실험 실행 (CPU 가능). Val 로만 평가하고 Test 는 읽지 않는다.

학습: Train 앞 구간(마지막 N일 제외) · 조기 종료: Train 마지막 N일(내부 홀드아웃) · 평가: Val 전체
결과: outputs/runs/<data_version>/<실험명>/{config.json, metrics.json, report.md, pred_val.parquet}
      outputs/runs/<data_version>/summary.csv  (실험마다 한 줄 추가)

사용: python scripts/run_baseline.py lgbm_basic lgbm_relhist ...     (configs/baselines.yaml 의 실험명)
      python scripts/run_baseline.py --all
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from whiteeye.baselines.fit_range import FitStats, scaler_fit_rows  # noqa: E402
from whiteeye.baselines.losses import group_size_weights  # noqa: E402
from whiteeye.baselines.models import (feature_sets, predict_lgbm, predict_torch, train_lgbm,  # noqa: E402
                                       train_torch)
from whiteeye.baselines.sampling import hash_unit, label_limited_mask, negative_undersample, positive_resample  # noqa: E402
from whiteeye.evaluate import EvalConfig, evaluate, to_markdown  # noqa: E402
from whiteeye.features.leakage import check_feature_names  # noqa: E402
from whiteeye.features.loader import all_feature_columns, load_matrix  # noqa: E402
from whiteeye.utils import env_dir, load_config, root_dir, rss_mb, save_json, set_seed, work_dir  # noqa: E402


class Data:
    """한 번 읽어 여러 실험에 재사용. 특성 묶음별 열 인덱스로 잘라 쓴다."""

    def __init__(self, dcfg, bcfg, profile: dict | None = None):
        """profile=None: 예비 실험 방식(Train 마지막 2일 = 내부 홀드아웃, 음성 표본화는 common 값).
        profile: {train_days: [a, b], holdout_days: [c, d], train_neg_rate, holdout_neg_rate}
        (일 번호는 Train 첫날 = 0, 양 끝 포함. train_days 에 없는 Train 날짜는 특성 이력에만 쓰이고 학습에는 안 쓴다)"""
        env = env_dir(bcfg["common"]["env"], dcfg)
        self.cols = all_feature_columns(env)
        bad = check_feature_names(self.cols)
        if bad:
            raise RuntimeError(f"금지 특성 {bad}")
        self.sets = feature_sets(self.cols)
        seed = bcfg["common"]["seed"]
        X, m = load_matrix(env, ["train"], self.cols)
        hold_days = dcfg["split"]["train_internal_holdout_days"]
        last = int(m["day"].max())
        day = m["day"]
        if profile:
            (a, b), (c, d) = profile["train_days"], profile["holdout_days"]
            is_tr, is_ho = (day >= a) & (day <= b), (day >= c) & (day <= d)
            if (is_tr & is_ho).any():
                raise ValueError("train_days 와 holdout_days 가 겹침")
            tr_rate, ho_rate = profile["train_neg_rate"], profile["holdout_neg_rate"]
            tr_days, ho_days = [a, b], [c, d]
        else:
            is_ho = day > last - hold_days
            is_tr = ~is_ho
            tr_rate, ho_rate = bcfg["common"]["train_neg_rate"], bcfg["common"]["holdout_neg_rate"]
            tr_days, ho_days = [0, last - hold_days], [last - hold_days + 1, last]
        y = m["is_laundering"].astype(np.int8)
        # 변환 통계(정규화 · 범주 목록 · 결측 여부)는 학습 날짜 ∩ 9/2~5 의 표본화 전 전체 행에서만 구한다(DATA_SPEC §7-2)
        fit_rows = scaler_fit_rows(day, is_tr)
        self.fit = FitStats.fit(X[fit_rows], self.cols, self.CAT_COLS, day[fit_rows])
        del fit_rows
        tr_idx = np.flatnonzero(is_tr)
        ho_idx = np.flatnonzero(is_ho)
        if tr_rate < 1.0:
            tr_idx = tr_idx[negative_undersample(y[tr_idx], m["tx_id"][tr_idx], tr_rate, seed)]
        if ho_rate < 1.0:
            ho_idx = ho_idx[negative_undersample(y[ho_idx], m["tx_id"][ho_idx], ho_rate, seed + 1)]
        self.Xtr, self.ytr, self.tid_tr = X[tr_idx], y[tr_idx], m["tx_id"][tr_idx]
        self.Xho, self.yho = X[ho_idx], y[ho_idx]
        self.split_info = {"profile": (profile or {}).get("name", "prelim"), "train_days": tr_days, "holdout_days": ho_days,
                           "train_neg_rate": tr_rate, "holdout_neg_rate": ho_rate,
                           "n_train": len(tr_idx), "pos_train": int(self.ytr.sum()),
                           "n_holdout": len(ho_idx), "pos_holdout": int(self.yho.sum()),
                           "scaler_fit_days": self.fit.days, "n_scaler_fit": self.fit.n_rows}
        del X, m
        gc.collect()
        self.Xva, mv = load_matrix(env, ["val"], self.cols)
        ev = pl.read_parquet(work_dir(dcfg) / "eval_val.parquet")
        if not np.array_equal(ev["tx_id"].to_numpy(), mv["tx_id"]):
            raise RuntimeError("eval_val 과 특성 행 순서가 다름")
        self.eval_val = ev
        self.split_info.update(n_val=len(mv["tx_id"]), pos_val=int(mv["is_laundering"].sum()))
        txg = pl.read_parquet(work_dir(dcfg) / "tx_groups.parquet")
        g = pl.DataFrame({"tx_id": self.tid_tr.astype(np.uint32)}).join(txg, on="tx_id", how="left", maintain_order="left")
        self.gsize_tr = g["group_size"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        self.gid_tr = g["group_id"].cast(pl.Float64).fill_null(-1).to_numpy()
        self._scalers = {}
        print("data:", json.dumps(self.split_info), f"RSS {rss_mb():.0f}MB", flush=True)

    def view(self, fs):
        idx = [self.cols.index(c) for c in self.sets[fs]]
        return self.Xtr[:, idx], self.Xho[:, idx], self.Xva[:, idx], self.sets[fs]

    CAT_COLS = ("payment_format_code", "payment_currency_code", "receiving_currency_code", "src_entity_type", "dst_entity_type")

    def catmiss(self, fs):
        """원인 분석용 입력: 범주 코드는 one-hot(적합 행에 있던 값만), 결측이 있는 열은 결측 표시 열 추가.
        기본 scaled() 는 범주 코드를 숫자로 log · 표준화하고 결측을 중앙값으로 채운다(정보 손실 가능)."""
        key = ("catmiss", fs)
        if key not in self._scalers:
            Xtr_raw, Xho_raw, Xva_raw, cols = self.view(fs)
            Str, Sho, Sva, _ = self.scaled(fs)
            num = [j for j, c in enumerate(cols) if c not in self.CAT_COLS]
            cats = [j for j, c in enumerate(cols) if c in self.CAT_COLS]
            miss = [j for j in num if self.fit.has_nan[cols[j]]]
            vocab = {j: self.fit.vocab[cols[j]] for j in cats}

            def build(raw, sc):
                parts = [sc[:, num]]
                for j in cats:
                    parts.append((raw[:, j:j + 1] == vocab[j][None, :]).astype(np.float32))
                if miss:
                    parts.append(np.isnan(raw[:, miss]).astype(np.float32))
                return np.ascontiguousarray(np.concatenate(parts, axis=1))

            names = ([cols[j] for j in num] + [f"{cols[j]}={int(v)}" for j in cats for v in vocab[j]]
                     + [f"{cols[j]}_isna" for j in miss])
            self._scalers[key] = (build(Xtr_raw, Str), build(Xho_raw, Sho), build(Xva_raw, Sva), names)
        return self._scalers[key]

    def scaled(self, fs):
        if fs not in self._scalers:
            Xtr, Xho, Xva, cols = self.view(fs)
            sc = self.fit.scaler_for([self.cols.index(c) for c in cols])   # 9/2~5 적합 통계(__init__)
            self._scalers[fs] = (sc.transform(Xtr), sc.transform(Xho), sc.transform(Xva), cols)
        return self._scalers[fs]


def run_one(name, spec, D: Data, dcfg, bcfg, ecfg: EvalConfig, out_root: Path, data_version: str,
            model_seed: int | None = None):
    seed = model_seed if model_seed is not None else bcfg["common"]["seed"]
    set_seed(seed)
    fs, model = spec["feature_set"], spec["model"]
    timing = {}
    ytr = D.ytr
    rows = np.arange(len(ytr))
    if spec.get("pos_resample"):
        rows = positive_resample(ytr, float(spec["pos_resample"]), seed)
    if spec.get("train_frac") is not None:  # 학습량 곡선(원인 분석용): 양성 · 음성 모두 같은 비율로 줄임(tx_id 해시, 고정)
        rows = rows[hash_unit(D.tid_tr[rows], 7) < float(spec["train_frac"])]
    weight = None
    if spec.get("group_weight_power") is not None:
        weight = group_size_weights(ytr, D.gsize_tr, float(spec["group_weight_power"]), spec.get("ungrouped_policy", "unit"))
    mask = None
    if spec.get("label_known_frac") is not None:
        mask = label_limited_mask(ytr, D.gid_tr, float(spec["label_known_frac"]), spec.get("label_hide_by", "group"), seed)
    log_lines = []
    log = lambda s: (print(s, flush=True), log_lines.append(s))  # noqa: E731
    t0 = time.perf_counter()
    if model == "lgbm":
        # impute: MLP 와 같은 전처리(log · 표준화 · 결측 중앙값) 입력 — 트리에서 결측 정보가 얼마나 중요한지 확인용
        Xtr, Xho, Xva, cols = D.scaled(fs) if spec.get("impute") else D.view(fs)
        if spec.get("drop_cols"):  # 원인 · 개선 실험: 지정한 열만 뺀다(없는 이름이면 오류)
            miss = [c for c in spec["drop_cols"] if c not in cols]
            if miss:
                raise ValueError(f"drop_cols 에 없는 열: {miss}")
            keep_idx = [i for i, c in enumerate(cols) if c not in set(spec["drop_cols"])]
            Xtr, Xho, Xva, cols = Xtr[:, keep_idx], Xho[:, keep_idx], Xva[:, keep_idx], [cols[i] for i in keep_idx]
        params = {**bcfg["lgbm"], **spec.get("params", {}),
                  **{k: spec[k] for k in ("focal_alpha", "focal_gamma") if k in spec}}
        w = weight
        Xt, yt = Xtr[rows], ytr[rows]
        if mask is not None:  # LightGBM: 라벨 모르는 표본은 학습에서 제외(가중치 0 과 동일)
            keep = mask[rows] > 0
            Xt, yt = Xt[keep], yt[keep]
            w = None if w is None else w[rows][keep]
        elif w is not None:
            w = w[rows]
        m = train_lgbm(Xt, yt, Xho, D.yho, params, seed, weight=w, loss=spec["loss"], feature_names=cols, log=log)
        timing["train_sec"] = round(time.perf_counter() - t0, 2)
        t1 = time.perf_counter()
        s = predict_lgbm(m, Xva)
        timing["infer_val_sec"] = round(time.perf_counter() - t1, 2)
        from sklearn.metrics import average_precision_score
        extra = {"best_iteration": int(m.best_iteration_),
                 "holdout_ap_0906": float(average_precision_score(D.yho, predict_lgbm(m, Xho))),  # 설정 선택은 이 값으로
                 "top_features": sorted(zip(cols, m.booster_.feature_importance("gain").tolist()),
                                        key=lambda x: -x[1])[:15]}
    else:
        Xtr, Xho, Xva, cols = D.catmiss(fs) if spec.get("input") == "catmiss" else D.scaled(fs)
        cfg = {**bcfg[model], **spec.get("params", {}), **{k: spec[k] for k in ("focal_alpha", "focal_gamma") if k in spec}}
        m = train_torch(Xtr[rows], ytr[rows], Xho, D.yho, cfg, seed, loss=spec["loss"],
                        weight=None if weight is None else weight[rows], mask=None if mask is None else mask[rows],
                        device="cpu", log=log)
        timing["train_sec"] = round(time.perf_counter() - t0, 2)
        t1 = time.perf_counter()
        s = predict_torch(m, Xva)
        timing["infer_val_sec"] = round(time.perf_counter() - t1, 2)
        extra = {"history": m.history, "n_params": int(sum(p.numel() for p in m.parameters()))}
    timing["rss_mb"] = round(rss_mb(), 1)
    meta = {"experiment": name, "spec": spec, "data_version": data_version, "seed": seed, "feature_set": fs,
            "n_features": len(cols), "split": D.split_info, "eval_split": "val",
            "platform": {"python": platform.python_version(), "machine": platform.machine(), "device": "cpu"},
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    rep = evaluate(D.eval_val, s, ecfg, timing=timing, meta=meta)
    od = out_root / name
    od.mkdir(parents=True, exist_ok=True)
    save_json({"spec": spec, "model_params": bcfg["lgbm"] if model == "lgbm" else bcfg[model], "common": bcfg["common"],
               "features": cols, **meta}, od / "config.json")
    save_json({**rep, "extra": extra}, od / "metrics.json")
    pl.DataFrame({"tx_id": D.eval_val["tx_id"], "score": s}).write_parquet(od / "pred_val.parquet")
    (od / "report.md").write_text(to_markdown(rep, f"{name} (Val, {data_version})") + "\n\n```\n" + "\n".join(log_lines) + "\n```\n",
                                  "utf-8")
    k = str(ecfg.k_default)
    row = {"experiment": name, "model": model, "feature_set": fs, "loss": spec["loss"],
           "variant": ",".join(f"{a}={b}" for a, b in spec.items() if a not in ("model", "feature_set", "loss")),
           "AP": rep["average_precision"], f"R@{k}_daily": rep["at_k"][k]["daily"]["recall"],
           f"P@{k}_daily": rep["at_k"][k]["daily"]["precision"], "R@100_daily": rep["at_k"]["100"]["daily"]["recall"],
           "R@1000_daily": rep["at_k"]["1000"]["daily"]["recall"], "F1_valbest": rep["f1"]["f1"],
           "group_discovery": rep["groups"].get("group_discovery_rate"),
           "first_seen_group_discovery": rep["groups"].get("first_seen_groups", {}).get("rate"),
           "ungrouped_recall": rep["groups"].get("ungrouped_positives", {}).get("recall"),
           "train_sec": timing["train_sec"], "infer_val_sec": timing["infer_val_sec"], "seed": seed,
           "data_version": data_version, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    fp = out_root / "summary.csv"
    df = pl.DataFrame([row])
    if fp.exists():
        old = pl.read_csv(fp).filter(pl.col("experiment") != name)
        df = pl.concat([old, df], how="diagonal_relaxed")
    df.write_csv(fp)
    print(f"== {name}: AP {row['AP']:.4f} R@{k}d {row[f'R@{k}_daily']:.4f} train {timing['train_sec']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", help="모델 시드만 바꿔 반복(데이터 표본은 common.seed 고정). 결과명에 _s<seed>")
    ap.add_argument("--profile", default=None,
                    help="configs/baselines.yaml 의 split_profiles 이름. 주면 결과를 runs/<버전>/<프로필>/ 에 따로 저장")
    a = ap.parse_args()
    dcfg, bcfg = load_config("data"), load_config("baselines")
    ecfg = EvalConfig.from_yaml(load_config("eval"))
    if "val" not in ecfg.eval_splits or "test" in ecfg.eval_splits:
        raise SystemExit("이 스크립트는 Val 평가 전용")
    man = json.loads((work_dir(dcfg) / "data_manifest.json").read_text("utf-8"))
    names = list(bcfg["experiments"]) if a.all else a.names
    unknown = [n for n in names if n not in bcfg["experiments"]]
    if unknown or not names:
        raise SystemExit(f"실험명 확인: {unknown or '없음'}")
    out_root = root_dir("outputs", dcfg) / "runs" / man["data_version"]
    profile = None
    if a.profile:
        profile = {"name": a.profile, **bcfg["split_profiles"][a.profile]}
        out_root = out_root / a.profile
    D = Data(dcfg, bcfg, profile)
    if a.seeds:
        jobs = [(f"{n}_s{sd}", bcfg["experiments"][n], sd) for n in names for sd in a.seeds]
    else:
        jobs = [(n, bcfg["experiments"][n], None) for n in names]
    for n, spec, sd in jobs:
        try:
            run_one(n, spec, D, dcfg, bcfg, ecfg, out_root, man["data_version"], model_seed=sd)
        except Exception as e:  # 실패는 기록하고 다음 실험으로
            import traceback
            msg = traceback.format_exc()
            print(f"!! {n} 실패: {e}\n{msg}", flush=True)
            (out_root / n).mkdir(parents=True, exist_ok=True)
            (out_root / n / "FAILED.txt").write_text(msg, "utf-8")
        gc.collect()


if __name__ == "__main__":
    main()
