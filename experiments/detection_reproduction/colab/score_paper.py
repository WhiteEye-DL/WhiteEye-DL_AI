"""논문 구간 모델(학습 9/1~6, 검증 9/7~8)의 저장된 가중치로 채점한다. 학습은 하지 않는다. all_banks/score_later.py 를 이 구간에 맞춘 것.

1단계(기본): 9/8 까지만 읽는다. 은행 24곳의 9/7~8 을 다시 채점하고, 001 · 012 · 070 은 저장된 pred_dev.parquet 과 대조한다.
             은행별 F1 기준값을 9/7~8 로 정해 thresholds.json 에 남긴다.
2단계(--open-test): 1단계를 통과한 폴더에서만 된다. 9/18 까지 읽고 9/9~18 을 채점한다. 팀 동의 뒤에만 쓴다.
             9/9 이후 거래를 넣고 다시 채점한 9/7~8 점수가 1단계와 다르면 멈춘다(뒤 거래가 앞 점수에 섞이는지 확인).

은행마다 그 은행이 보는 거래만 따로 모으고, 같은 특성 함수와 캐시 manifest 의 9/1~6 적합값(범주 목록 · 평균 · 표준편차)을 쓴다.
날짜 번호는 9/1 = 0 이다. 은행 · 모델 · 시드마다 저장하므로 끊기면 같은 명령을 다시 실행한다. 점수는 화면에 찍지 않는다.
"""
import argparse
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--study", type=Path, required=True, help="논문 구간 학습 코드 폴더(whiteeye_all_bank, experiments 가 있는 곳)")
p.add_argument("--cache", type=Path, required=True, help="입력 특성 폴더. <출력>/cache 나 그 로컬 사본 <work>/data")
p.add_argument("--raw", type=Path, required=True)
p.add_argument("--runs", type=Path, nargs="+", required=True, help="학습 출력 폴더. 여러 개를 줄 수 있다. 설정 ID 는 알아서 찾는다")
p.add_argument("--out", type=Path, required=True)
p.add_argument("--local", type=Path, default=Path("/content/score_paper_tmp"), help="은행별 색인을 잠깐 두는 곳(드라이브가 아닌 곳)")
p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
p.add_argument("--models", nargs="+", default=["lightgbm", "gat", "gine", "gine_gan"])
p.add_argument("--tol", type=float, default=1e-3, help="점수(로짓)의 허용 최대 차이. GPU 계산 순서 차이만 허용한다")
p.add_argument("--open-test", action="store_true", help="9/9~18 을 읽고 채점한다. 팀 동의 뒤에만 쓴다")
p.add_argument("--test-banks", nargs="+", help="시험용: 가짜 데이터의 은행 목록")
a = p.parse_args()
sys.dont_write_bytecode = True
sys.path.insert(0, str(a.study.resolve()))
sys.stdout.reconfigure(encoding="utf-8")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
import torch  # noqa: E402
from experiments.bank_detection import storage as S  # noqa: E402
from experiments.bank_detection.data import AMOUNTS, CATEGORIES  # noqa: E402
from experiments.bank_detection.evaluation import best_f1_threshold  # noqa: E402
from experiments.bank_detection.history import RAW_SCHEMA, feature_columns  # noqa: E402
from whiteeye_all_bank import augment as A, data as D, run as R  # noqa: E402

D.KEY_SPAN = 20 * D.MINUTES_IN_DAY               # 원래 9일. 9/18 까지 들어가도 계좌끼리 겹치지 않게 한다
FIT_END, DEV, TEST = 5, (6, 7), (8, 17)          # 학습 9/1~6, 검증 9/7~8, 평가 9/9~18(9/9~10 은 표를 만들 때 나눈다)
LAST = TEST[1] if a.open_test else DEV[1]
CHOSEN = ("001", "012", "070")                   # 모델 선정에 쓴 은행. pred_dev 가 있다
# 메인 실험과 같은 24곳(9/2~5 양성 10건 이상, 9/6 양성 5건 이상). 은행 ID 는 문자열이다: 012 와 0012 는 다른 은행
BANKS = a.test_banks or [*CHOSEN, "0119", "0211", "0222", "020", "0048309", "011", "01420", "01547", "0213", "008771", "023", "0049365", "019329",
                         "0026174", "0020486", "0026302", "021918", "001267", "0112931", "021749", "022"]
SETTINGS = ("batch", "fanout", "epochs", "patience", "trees", "gan_epochs", "head_epochs", "head_steps", "head_negatives")


def scan(last):
    """원본에서 9/1 부터 last 번째 날까지만."""
    date = pl.col("timestamp").str.slice(0, 10)
    return (pl.scan_csv(a.raw, schema=RAW_SCHEMA, has_header=False, skip_rows=1, row_index_name="tx_id")
            .filter(date.is_between(pl.lit("2022/09/01"), pl.lit(f"2022/09/{last + 1:02d}")))
            .with_columns((pl.col("timestamp").str.strptime(pl.Datetime, "%Y/%m/%d %H:%M") - D.ORIGIN).dt.total_minutes().cast(pl.Int32).alias("t"))
            .with_columns((pl.col("t") // D.MINUTES_IN_DAY).cast(pl.Int8).alias("day")))


def bank_codes():
    """은행 번호표. 9/1~8 의 은행 이름으로 만들어 캐시와 같게 하고, 9/9 이후 처음 나온 은행은 뒤에 붙인다."""
    names = []
    for last in sorted({DEV[1], LAST}):
        x = scan(last).select("from_bank", "to_bank").collect()
        names += sorted((set(x["from_bank"].unique()) | set(x["to_bank"].unique())) - set(names))
    return {b: i for i, b in enumerate(names)}


class OneBank(D.BankViews):
    """은행 하나의 시야. 표 · 그래프를 만드는 함수는 원래 클래스의 것을 그대로 쓴다."""

    def __init__(self, manifest, arrays, code):
        self.manifest, self.a = manifest, arrays
        self.category_sizes = [len(manifest["vocabulary"][c]) + 1 for c in CATEGORIES]
        self.eye = [np.eye(n, dtype=np.float32) for n in self.category_sizes]
        assert (arrays["view"] == code).all()
        self.rows = {k: np.flatnonzero((arrays["day"] >= lo) & (arrays["day"] <= min(hi, LAST))) for k, (lo, hi) in (("dev", DEV), ("test", TEST))}


def build(bank, code, codes, pool, cached, targets, manifest, folder):
    """한 은행의 행 · 특성 · 색인. 캐시에 있는 행은 전부 대조하고, 다르면 멈춘다."""
    e = (pool.filter((pl.col("from_bank") == bank) | (pl.col("to_bank") == bank))
         .with_columns(pl.col("from_bank").replace_strict(codes, return_dtype=pl.Int32).alias("from_code"),
                       pl.col("to_bank").replace_strict(codes, return_dtype=pl.Int32).alias("to_code"),
                       pl.lit(code, dtype=pl.Int32).alias("view"),
                       pl.concat_str("from_bank", "from_account", separator=":").alias("source"),
                       pl.concat_str("to_bank", "to_account", separator=":").alias("destination")).sort("t", "tx_id"))
    arrays = {k: e[k].to_numpy() for k in ("t", "day", "tx_id", "view")}
    old = np.flatnonzero(cached["view"] == code)
    m = int((arrays["day"] <= (DEV[1] if bank in targets else FIT_END)).sum())      # 캐시에는 세 은행만 9/8 까지, 나머지는 9/6 까지 있다
    if len(old) != m or not np.array_equal(cached["tx_id"][old], arrays["tx_id"][:m]):
        raise SystemExit(f"{bank}: 캐시의 거래와 다름(캐시 {len(old)}행, 원본 {m}행)")
    # 계좌 번호는 캐시의 것을 쓴다(이웃 추출이 번호로 정해진다). 캐시에 없는 계좌는 나온 순서대로 뒤에 새 번호를 붙인다
    name = np.stack((e["source"].to_numpy(), e["destination"].to_numpy()), 1)
    number = np.stack((cached["src"][old], cached["dst"][old]), 1)
    ids = dict(zip(name[:m].ravel(), number.ravel().tolist()))
    if len(set(ids.values())) != len(ids) or any(ids[x] != y for x, y in zip(name[:m].ravel(), number.ravel().tolist())):
        raise SystemExit(f"{bank}: 계좌와 계좌 번호가 일대일이 아님")
    n0, fresh = len(cached["local_node"]), []
    for x in name[m:].ravel():
        if x not in ids:
            ids[x] = n0 + len(fresh)
            fresh.append(x)
    ends = np.array([ids[x] for x in name.ravel()], dtype=np.int32).reshape(-1, 2)
    local = np.r_[np.asarray(cached["local_node"]), np.array([x.split(":")[0] == bank for x in fresh], dtype=bool)]
    n = n0 + len(fresh)
    if not np.array_equal(local[ends], np.stack((e["from_code"] == code, e["to_code"] == code), 1)):
        raise SystemExit(f"{bank}: 자기 은행 계좌 표시가 다름")
    if arrays["t"].max() >= D.KEY_SPAN or n * n * D.KEY_SPAN >= 2 ** 63:              # 색인 열쇠가 다른 계좌로 넘어가거나 int64 를 넘는지
        raise SystemExit(f"{bank}: 날짜나 계좌 수가 색인 범위를 넘음")
    arrays.update(src=ends[:, 0], dst=ends[:, 1], y=e["is_laundering"].to_numpy(), local_node=local,
                  category=e.select([pl.col(c).replace_strict(dict(zip(v, range(1, len(v) + 1))), default=0, return_dtype=pl.Int16).alias(c)
                                     for c, v in manifest["vocabulary"].items()]).to_numpy())
    # 특성: 원래 write_features 와 같은 식. 평균 · 표준편차만 새로 재지 않고 캐시에 저장된 9/1~6 값을 쓴다
    spec, x = manifest["features"], np.empty((e.height, D.FEATURE_COUNT), dtype=np.float32)

    def put(i, title, raw, gap=False):
        if spec[i]["name"] != title:
            raise SystemExit(f"특성 순서가 다름: {i} {title} / {spec[i]['name']}")
        if spec[i]["transform"] == "identity":
            x[:, i] = raw
        else:
            x[:, i] = (np.log1p(raw) - spec[i]["mean"]) / spec[i]["std"]
            if gap:
                x[raw == 0, i] = 0

    angle = arrays["t"] % D.MINUTES_IN_DAY * (2 * np.pi / D.MINUTES_IN_DAY)
    for i, c in enumerate(AMOUNTS):
        put(i, c, e[c].to_numpy())
    for i, (c, v) in enumerate((("sin_time", np.sin(angle)), ("cos_time", np.cos(angle)), ("local_source", e["view"] == e["from_code"]), ("local_target", e["view"] == e["to_code"]),
                                ("same_bank", e["from_code"] == e["to_code"]), ("cross_currency", e["payment_currency"] != e["receiving_currency"])), 2):
        put(i, c, np.asarray(v))
    at = {"history": 8, "relation": 44}
    for block, c, raw, _ in feature_columns(e, arrays, n):
        put(at[block], c, raw, c.endswith("_gap_minutes"))
        at[block] += 1
    if at != {"history": 44, "relation": 52} or not np.isfinite(x).all():
        raise SystemExit(f"{bank}: 특성 수가 다르거나 빈 값이 있음")
    gap = {"features": float(np.abs(x[:m] - cached["features"][old]).max()), **{k: int((arrays[k][:m] != cached[k][old]).sum()) for k in ("category", "y", "t", "day")}}
    if max(gap.values()) > 1e-6:
        raise SystemExit(f"{bank}: 캐시에 있는 행의 값이 다름 {gap}")
    arrays["features"] = x
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    D.write_index(arrays, n, folder)
    arrays |= {q.stem: np.load(q) for q in folder.glob("*.npy")}
    shutil.rmtree(folder)
    return OneBank(manifest, arrays, code), m


class Models:
    """저장된 모델 찾기 · 불러오기. 채점 함수는 원래 코드의 predict 를 쓴다."""

    def __init__(self):
        runs = {q.parent.resolve() for r in a.runs for pattern in ("config.json", "runs/*/config.json", "*/runs/*/config.json") for q in r.glob(pattern)}
        self.config = {r: S.read_json(r / "config.json") for r in sorted(runs)}
        if not runs or len({str([c[k] for k in SETTINGS]) for c in self.config.values()}) != 1:
            raise SystemExit(f"--runs 에 설정이 없거나 서로 다른 학습 설정이 섞임: {[str(r) for r in sorted(runs)]}")
        self.place, self.kept, self.device = {}, {}, torch.device(a.device)

    def file(self, model, seed):
        """학습이 끝난 모델 파일. 서로 다른 것이 둘 이상이면 고르지 않고 멈춘다."""
        if (model, seed) not in self.place:
            best = "best.txt" if model == "lightgbm" else "best.pt"
            found = [f for f in (r / f"seed_{seed}" / model / best for r in self.config)
                     if f.is_file() and (f.parent / "training.json").is_file() and all((f.parent / b / "pred_dev.parquet").is_file() for b in CHOSEN)]
            if len({S.checksum(f) for f in found}) != 1:
                raise SystemExit(f"{model} 시드 {seed}: 끝난 모델이 {'없음' if not found else '여러 개임. --runs 를 줄인다 ' + str([str(f) for f in found])}")
            self.place[model, seed] = found[0]
        return self.place[model, seed]

    def load(self, model, seed, sizes):
        if (model, seed) in self.kept:
            return self.kept[model, seed]
        f = self.file(model, seed)
        if model == "lightgbm":
            got = lgb.Booster(model_str=f.read_text(encoding="utf-8"))
        elif model == "gine_gan":
            if S.read_json(f.parent / "encoder.json")["checkpoint_sha256"] != S.checksum(self.file("gine", seed)):
                raise SystemExit(f"{f}: 이 보정층의 바탕 GINe 가 아님")
            got = None                       # 보정 0에폭이 최고면 원래 코드도 GINe 점수를 그대로 쓴다
            if S.read_json(f.parent / "training.json")["best_epoch"]:
                got = A.ConservativeHead(self.load("gine", seed, sizes).model.classifier).to(self.device)
                got.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
                got.eval()
        else:
            c = self.config[f.parents[2]]
            got = R.GNN(SimpleNamespace(category_sizes=sizes), model, SimpleNamespace(batch=c["batch"], fanout=c["fanout"]), seed, self.device)
            got.model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        self.kept[model, seed] = got
        return got

    def score(self, view, model, seed, rows):
        if not len(rows):
            return np.empty(0)
        got = self.load(model, seed, view.category_sizes)
        if model == "lightgbm":
            out = got.predict(view.tabular(rows), raw_score=True, num_threads=2)
        else:
            network = self.load("gine", seed, view.category_sizes) if model == "gine_gan" else got
            network.data = view
            if model != "gine_gan" or got is None:
                out = network.predict(rows)
            else:
                vectors = network.predict(rows, embedding=True)
                with torch.inference_mode():
                    out = np.concatenate([got(torch.as_tensor(q, device=self.device))[0].cpu().numpy() for q in np.array_split(vectors, len(rows) // 8192 + 1)])
        if not np.isfinite(out).all():
            raise SystemExit(f"{model} 시드 {seed}: 빈 점수")
        return out.astype(float)


def check_saved(models, jobs):
    """1단계: 세 은행의 9/7~8 점수를 학습 때 저장한 pred_dev 와 대조. 다르면 멈춘다."""
    out = []
    for bank in CHOSEN:
        for m, s in jobs:
            here, saved = pl.read_parquet(a.out / "dev" / bank / f"{m}_s{s}.parquet"), models.file(m, s).parent / bank
            t = pl.read_parquet(saved / "pred_dev.parquet")
            if not np.array_equal(t["tx_id"].to_numpy(), here["tx_id"].to_numpy()):
                raise SystemExit(f"{bank} {m} 시드 {s}: 저장된 9/7~8 점수와 거래가 다름")
            y, want, score = here["y"].to_numpy(), t["score"].to_numpy().astype(float), here["score"].to_numpy()
            out.append({"bank": bank, "model": m, "seed": s, "max_diff": float(np.abs(want - score).max()),
                        "ap_diff": float(abs(average_precision_score(y, want) - average_precision_score(y, score))),
                        "threshold_diff": abs(S.read_json(saved / "metrics_dev.json")["threshold"] - best_f1_threshold(y, score))})
            if out[-1]["max_diff"] > a.tol:
                raise SystemExit(f"저장된 점수와 다름. 여기서 멈춤: {out[-1]}")
    S.save_json(a.out / "check_saved_scores.json", out)
    print(f"CHECK_OK: 저장된 9/7~8 점수 {len(out)}개와 대조. 최대 차이 점수 {max(c['max_diff'] for c in out):.1e}, AP {max(c['ap_diff'] for c in out):.1e}, "
          f"F1 기준값 {max(c['threshold_diff'] for c in out):.1e}", flush=True)


def save_thresholds(jobs):
    """은행 · 모델 · 시드별 F1 기준값을 9/7~8 로 정한다. 9/7~8 양성이 0건이면 정할 수 없어 null 로 둔다."""
    out = {}
    for bank in BANKS:
        out[bank] = {}
        for m, s in jobs:
            t = pl.read_parquet(a.out / "dev" / bank / f"{m}_s{s}.parquet")
            out[bank][f"{m}_s{s}"] = best_f1_threshold(t["y"].to_numpy(), t["score"].to_numpy()) if t["y"].sum() else None
    S.save_json(a.out / "thresholds.json", out)
    print(f"F1 기준값 저장. 9/7~8 양성이 0건이라 정할 수 없는 은행: {[b for b in BANKS if None in out[b].values()]}", flush=True)


def main():
    t0 = time.monotonic()
    torch.set_num_threads(2)
    models, jobs = Models(), [(m, s) for s in a.seeds for m in a.models]
    cache = next((q for q in (a.cache, *(a.cache / c["data_id"] for c in models.config.values())) if (q / "manifest.json").is_file()), None)
    if cache is None:
        raise SystemExit(f"{a.cache}: 학습에 쓴 입력 특성이 없음")
    manifest = S.read_json(cache / "manifest.json")
    if not str(manifest.get("split")).startswith("paper") or set(manifest["target_codes"]) != set(CHOSEN):
        raise SystemExit(f"{cache}: 논문 구간 캐시가 아님")
    if S.checksum(a.raw) != manifest["raw"]:
        raise SystemExit("원본이 캐시를 만든 파일과 다름")
    sign = {"data_id": manifest["data_id"], "code": R.source_id(), "banks": BANKS, "key_span_days": D.KEY_SPAN // D.MINUTES_IN_DAY,
            "weights": {f"{m}_s{s}": S.checksum(models.file(m, s)) for m, s in jobs}}
    f = a.out / "signature.json"
    if f.is_file() and S.read_json(f) != sign:
        raise SystemExit(f"{a.out}: 다른 모델이나 입력으로 만든 결과가 있음. --out 을 바꾼다")
    if a.open_test and not (f.is_file() and (a.out / "thresholds.json").is_file()):
        raise SystemExit("먼저 --open-test 없이 실행해 9/7~8 재현을 확인하고 F1 기준값을 정한다")
    S.save_json(f, sign)
    for r, c in models.config.items():
        if c["data_id"] != sign["data_id"] or c["source"] != sign["code"]:
            print(f"주의: {r} 의 학습 코드({c['source'][:12]})나 입력({c['data_id']})이 지금({sign['code'][:12]}, {sign['data_id']})과 다름. 점수 대조로 판단한다", flush=True)
    for (m, s), q in models.place.items():
        print(f"모델 {m} 시드 {s}: {q}", flush=True)

    cached = {q.stem: np.load(q, mmap_mode="r") for q in cache.glob("*.npy") if q.stem in ("view", "tx_id", "src", "dst", "day", "t", "y", "category", "features", "local_node")}
    cached["view"] = np.asarray(cached["view"])
    codes = bank_codes()
    if any(codes[b] != c for b, c in manifest["target_codes"].items()) or set(BANKS) - set(codes):
        raise SystemExit("은행 번호표가 캐시와 다르거나 없는 은행이 있음")
    keep = ["tx_id", "t", "day", "is_laundering", "from_bank", "from_account", "to_bank", "to_account", *CATEGORIES, *AMOUNTS]
    pool = scan(LAST).filter(pl.col("from_bank").is_in(BANKS) | pl.col("to_bank").is_in(BANKS)).select(keep).collect()
    print(f"은행 {len(BANKS)}곳 × 모델 {len(jobs)}개. 읽은 날짜 9/{pool['day'].min() + 1}~9/{pool['day'].max() + 1}", flush=True)
    part, worst = "test" if a.open_test else "dev", 0.
    for i, bank in enumerate(BANKS, 1):
        need = [(m, s) for m, s in jobs if not (a.out / part / bank / f"{m}_s{s}.parquet").is_file()]
        if need:
            t = time.monotonic()
            view, m0 = build(bank, codes[bank], codes, pool, cached, manifest["target_codes"], manifest, a.local / bank)
            for m, s in need:
                if a.open_test:              # 9/9 이후 거래가 들어가도 9/7~8 점수는 1단계와 같아야 한다
                    before, w = pl.read_parquet(a.out / "dev" / bank / f"{m}_s{s}.parquet"), view.rows["dev"]
                    gap = np.abs(before["score"].to_numpy() - models.score(view, m, s, w)).max() if np.array_equal(before["tx_id"].to_numpy(), view.a["tx_id"][w]) else np.inf
                    if gap > a.tol:
                        raise SystemExit(f"{bank} {m} 시드 {s}: 9/9 이후를 넣자 9/7~8 점수가 달라짐({gap:.1e}). 여기서 멈춤")
                    worst = max(worst, float(gap))
                w = view.rows[part]
                S.atomic(a.out / part / bank / f"{m}_s{s}.parquet", pl.DataFrame({"tx_id": view.a["tx_id"][w], "day": view.a["day"][w], "y": view.a["y"][w], "score": models.score(view, m, s, w)}).write_parquet)
            print(f"[{i}/{len(BANKS)}] {bank}: {len(view.rows[part]):,}건, 모델 {len(need)}개, {time.monotonic() - t:.0f}초 (캐시 대조 {m0:,}행)", flush=True)
            del view
        if not a.open_test and bank == BANKS[max(BANKS.index(b) for b in CHOSEN)]:
            check_saved(models, jobs)
    if a.open_test:
        print(f"SAME_AS_BEFORE: 9/9 이후 거래를 넣은 뒤 9/7~8 점수의 최대 차이 {worst:.1e}(이번에 채점한 것만)", flush=True)
    else:
        save_thresholds(jobs)
    S.save_json(a.out / f"done_{part}.json", {"models": [f"{m}_s{s}" for m, s in jobs]})
    print(f"{'TEST' if a.open_test else 'DEV'}_DONE {len(BANKS)}곳 · {time.monotonic() - t0:.0f}초 → {a.out}", flush=True)


if __name__ == "__main__":
    main()
