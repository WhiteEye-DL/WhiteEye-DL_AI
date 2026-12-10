"""Colab · Kaggle(T4) 노트북 생성. 셀 내용은 여기서만 고친다(노트북 직접 수정 금지 → 다시 생성).

python scripts/make_notebooks.py            # notebooks/gpu_*.ipynb 생성
python scripts/make_notebooks.py --execute  # 로컬 CPU 에서 실행해 오류 없는지 확인(GPU 실행 확인 아님)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parents[1]
NB = REPO / "notebooks"

SETUP = r'''# ── 0. 공통 준비: 플랫폼 판별 · 저장소 · 설치 · 경로 ─────────────────────────────
import os, sys, subprocess
from pathlib import Path
# ▶ 설정 — 필요하면 이 두 줄만 바꾼다
os.environ.setdefault("WHITEEYE_SMOKE", "1")       # 1 = 작은 합성 데이터(데이터 · Drive 불필요), 0 = 실제 Train/Val
BRANCH = "feat/common-data-eval"                    # 팀 합의 후 main 에 합쳐지면 "main"
IN_COLAB = bool(os.environ.get("COLAB_RELEASE_TAG"))
IN_KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
SMOKE = os.environ["WHITEEYE_SMOKE"] == "1"
USE_DRIVE = IN_COLAB and os.environ.get("WHITEEYE_USE_DRIVE", "0" if SMOKE else "1") == "1"   # 실제 데이터일 때만 Drive 연결
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
if os.environ.get("WHITEEYE_REPO"):
    REPO = Path(os.environ["WHITEEYE_REPO"])
elif IN_COLAB or IN_KAGGLE:
    REPO = Path("/content/WhiteEye-DL_AI" if IN_COLAB else "/kaggle/working/WhiteEye-DL_AI")
    if not REPO.exists():
        subprocess.run(["git", "clone", "-b", BRANCH, "https://github.com/WhiteEye-DL/WhiteEye-DL_AI.git", str(REPO)], check=True)
else:
    REPO = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if IN_COLAB or IN_KAGGLE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "requirements-gpu.txt")], check=True)
sys.path.insert(0, str(REPO / "src"))
from whiteeye import gpu
ENV_NAME = {"source": "WHITEEYE_SOURCE_ROOT", "work": "WHITEEYE_WORK_ROOT", "outputs": "WHITEEYE_OUTPUT_ROOT"}
if USE_DRIVE or IN_KAGGLE:
    for k, v in gpu.default_roots().items():      # Drive · Kaggle 기본 경로(이미 설정돼 있으면 유지)
        os.environ.setdefault(ENV_NAME[k], v)
elif IN_COLAB:
    os.environ.setdefault("WHITEEYE_OUTPUT_ROOT", "/content/outputs")   # 스모크: 세션 안에서만 보관
from whiteeye.utils import root_dir
OUT = root_dir("outputs") / "gpu_runs"            # Colab: Drive 에 저장 → 세션이 끊겨도 체크포인트 유지
CKPT = root_dir("outputs") / "checkpoints"
CKPT.mkdir(parents=True, exist_ok=True)
print("REPO", REPO, "| OUT", OUT, "| SMOKE", SMOKE, "| DRIVE", USE_DRIVE)
'''

ENV = [
    ("md", "# GPU 00 — 환경 확인\n\nColab · Kaggle(T4)에서 **맨 먼저** 실행한다. 결과 JSON 의 `device` 가 `cuda` 일 때만 GPU 실행으로 기록한다.\n"
           "(AI 작성 초안 · 2026-12-09 Colab T4 에서 스모크(합성 데이터) 실행 확인, 실제 데이터 실행은 아직)"),
    ("code", SETUP),
    ("code", '''info = gpu.gpu_info()
import torch, numpy, scipy, sklearn, pyarrow
info.update(numpy=numpy.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, pyarrow=pyarrow.__version__)
info["version_mismatch"] = gpu.check_versions(REPO / "requirements-gpu.txt")
info'''),
    ("code", '''# 데이터 경로 확인 (없으면 공유 Drive 의 processed 폴더를 WHITEEYE_SOURCE_ROOT 아래에 둔다)
from whiteeye.utils import processed_dir, load_config
p = processed_dir(load_config("data"))
info["processed_dir"] = str(p)
info["processed_exists"] = (p / "env_A" / "labels.parquet").exists()
if info["processed_exists"]:
    import polars as pl
    info["labels_rows"] = pl.scan_parquet(p / "env_A" / "labels.parquet").select(pl.len()).collect().item()
{k: info[k] for k in ("processed_dir", "processed_exists")}'''),
    ("code", '''# 행렬곱 기준 측정(장치 속도 확인용)
st = {}
dev = "cuda" if torch.cuda.is_available() else "cpu"
n = 4096 if dev == "cuda" else 1024
a = torch.randn(n, n, device=dev)
with gpu.measure("matmul_x10", st):
    for _ in range(10):
        b = a @ a
info["bench"] = st
fp = gpu.export_results(info, OUT, f"env_check_{info['platform']}")
print(fp); st'''),
]

TAB = [
    ("md", "# GPU 01 — 정형 딥러닝(MLP · Residual MLP) 스모크 테스트\n\n"
           "체크포인트 저장 · 이어서 학습 · GPU 메모리/시간 측정 · OOM 시 배치 축소 · 결과 내보내기를 확인한다.\n"
           "`WHITEEYE_SMOKE=0` 이면 실제 Train/Val(환경 A)로 학습한다. Test 는 읽지 않는다. (AI 작성 초안)"),
    ("code", SETUP),
    ("code", '''import numpy as np, torch, polars as pl
from whiteeye.baselines.models import train_torch, predict_torch
from whiteeye.evaluate import EvalConfig, evaluate
from whiteeye.utils import set_seed
set_seed(42)
dev = "cuda" if torch.cuda.is_available() else "cpu"
if SMOKE:
    rng = np.random.default_rng(0)
    def make(n, days0):
        y = (rng.random(n) < 0.01).astype(np.int8)
        X = (rng.normal(size=(n, 32)) + y[:, None] * 0.4).astype(np.float32)
        return X, y, days0 + np.arange(n) * 2 // n
    Xtr, ytr, _ = make(40000, 0); Xho, yho, _ = make(10000, 2); Xva, yva, dva = make(20000, 4)
    ev = pl.DataFrame({"tx_id": np.arange(len(yva)), "day": dva, "is_laundering": yva})
else:
    from whiteeye.utils import load_config, env_dir, work_dir
    from whiteeye.features.loader import all_feature_columns, load_matrix
    from whiteeye.features.scaling import TrainOnlyScaler
    from whiteeye.baselines.sampling import negative_undersample
    dcfg = load_config("data"); env = env_dir("A", dcfg); cols = all_feature_columns(env)
    X, m = load_matrix(env, ["train"], cols); y = m["is_laundering"].astype(np.int8)
    ho = m["day"] > m["day"].max() - dcfg["split"]["train_internal_holdout_days"]
    tr_i = np.flatnonzero(~ho); tr_i = tr_i[negative_undersample(y[tr_i], m["tx_id"][tr_i], 0.2)]
    ho_i = np.flatnonzero(ho); ho_i = ho_i[negative_undersample(y[ho_i], m["tx_id"][ho_i], 0.2, 43)]
    sc = TrainOnlyScaler().fit(X[tr_i])
    Xtr, ytr, Xho, yho = sc.transform(X[tr_i]), y[tr_i], sc.transform(X[ho_i]), y[ho_i]
    del X
    Xva, mv = load_matrix(env, ["val"], cols); Xva = sc.transform(Xva)
    ev = pl.read_parquet(work_dir(dcfg) / "eval_val.parquet")
print(dev, Xtr.shape, Xho.shape, Xva.shape)'''),
    ("code", '''results = {"device": dev, "smoke": SMOKE, "runs": {}}
for arch in ["mlp", "resmlp"]:
    cfg = {"arch": arch, "hidden": [256, 128], "width": 128, "blocks": 3, "epochs": 3 if SMOKE else 12,
           "patience": 3, "lr": 1e-3}
    ck = str(CKPT / f"tab_{arch}_{'smoke' if SMOKE else 'real'}.pt")
    st = {}
    def fit(bs):
        return train_torch(Xtr, ytr, Xho, yho, {**cfg, "batch_size": bs}, seed=42, device=dev, ckpt_path=ck)
    with gpu.measure("train", st):
        model, used_bs = gpu.run_with_oom_retry(fit, 8192 if dev == "cuda" else 2048)
    with gpu.measure("infer_val", st):
        s = predict_torch(model, Xva)
    rep = evaluate(ev, s, EvalConfig(k_list=[100, 300, 500, 1000], k_default=500))
    results["runs"][arch] = {"batch_size": used_bs, "measure": st, "history": model.history, "headline": rep["headline"]}
    print(arch, st, rep["headline"])'''),
    ("code", '''# 체크포인트 재개 확인: 같은 경로로 다시 부르면 저장된 에폭 다음부터 이어서 학습(완료됐으면 바로 끝남)
m2 = train_torch(Xtr, ytr, Xho, yho, {"arch": "mlp", "hidden": [256, 128], "epochs": 3 if SMOKE else 12, "patience": 3,
                                      "batch_size": 2048}, seed=42, device=dev, ckpt_path=str(CKPT / f"tab_mlp_{'smoke' if SMOKE else 'real'}.pt"))
results["resume_check_epochs"] = [h["epoch"] for h in m2.history]
fp = gpu.export_results(results, OUT, f"tabular_dl_{'smoke' if SMOKE else 'real'}_{dev}")
print(fp)'''),
]

GNN = [
    ("md", "# GPU 02 — 일 단위 스냅샷 GNN 스모크 테스트\n\n"
           "날짜 d 거래 점수 = EdgeGNN(d 이전 거래로 만든 그래프). 체크포인트 · 재개 · GPU 메모리/시간 측정 · 결과 내보내기.\n"
           "`WHITEEYE_SMOKE=0` 이면 실제 환경 A 의 Train·Val 거래(약 421만 건)로 학습한다 — T4 16GB 에서 가능한지는 **아직 확인 안 됨**,\n"
           "먼저 `WINDOW_DAYS`(메시지 그래프에 넣을 최근 일수)를 작게 두고 메모리를 본다. Test 는 읽지 않는다. (AI 작성 초안)\n\n"
           "MEGA-PNA-lite 는 전종문 님 코드를 받은 뒤 이 노트북 형식(같은 데이터 · 같은 evaluate)으로 붙인다(재구현하지 않음)."),
    ("code", SETUP),
    ("code", '''import numpy as np, torch, polars as pl
from whiteeye.models.snapshot_train import SnapshotData, train_snapshot_gnn, predict_days, synthetic_graph
from whiteeye.evaluate import EvalConfig, evaluate
from whiteeye.utils import set_seed
set_seed(42)
dev = "cuda" if torch.cuda.is_available() else "cpu"
WINDOW_DAYS = None if SMOKE else 2
if SMOKE:
    g = synthetic_graph(n_nodes=3000, n_edges=40000, n_days=8, seed=0)
    tx_id = np.arange(len(g["y"]))
else:
    from whiteeye.utils import load_config, env_dir
    from whiteeye.features.loader import load_matrix
    from whiteeye.features.scaling import TrainOnlyScaler
    EDGE = ["log_amt_paid_usd", "log_amt_recv_usd", "cross_currency", "same_bank", "self_tx", "hour",
            "payment_format_code", "amt_is_integer"]
    env = env_dir("A", load_config("data"))
    X, m = load_matrix(env, ["train", "val"], EDGE, meta_cols=("tx_id", "src", "dst", "day", "split", "is_laundering"))
    sp = m["split"].astype(str); Xs = TrainOnlyScaler().fit(X[sp == "train"]).transform(X)
    g = dict(src=m["src"], dst=m["dst"], day=m["day"], y=m["is_laundering"], x_target=Xs, x_edge=Xs, split=sp)
    tx_id = m["tx_id"]
D = SnapshotData(**g, device=dev)
print(dev, "nodes", D.n_nodes, "edges", len(D.day))'''),
    ("code", '''st = {}
cfg = {"epochs": 3 if SMOKE else 5, "hidden": 64, "layers": 2, "lr": 1e-3, "window_days": WINDOW_DAYS, "loss": "weighted_bce"}
ck = str(CKPT / f"snapshot_gnn_{'smoke' if SMOKE else 'real'}.pt")
with gpu.measure("train", st):
    model = train_snapshot_gnn(D, cfg, seed=42, ckpt_path=ck)
val_days = sorted(set(D.day[D.split == "val"].tolist()))
with gpu.measure("infer_val", st):
    s = predict_days(model, D, val_days, WINDOW_DAYS)
mv = D.split == "val"
ev = pl.DataFrame({"tx_id": tx_id[mv], "day": D.day[mv], "is_laundering": D.y_np[mv].astype(int)})
rep = evaluate(ev, s[mv], EvalConfig(k_list=[100, 500, 1000] if not SMOKE else [10, 50], k_default=500 if not SMOKE else 50))
res = {"device": dev, "smoke": SMOKE, "cfg": cfg, "measure": st, "history": model.history, "headline": rep["headline"],
       "n_params": sum(p.numel() for p in model.parameters())}
fp = gpu.export_results(res, OUT, f"snapshot_gnn_{'smoke' if SMOKE else 'real'}_{dev}")
print(fp); res["measure"], res["headline"]'''),
]


def build(cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells]
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "accelerator": "GPU", "colab": {"gpuType": "T4"}}
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    NB.mkdir(exist_ok=True)
    books = {"gpu_00_env_check.ipynb": ENV, "gpu_01_tabular_dl_smoke.ipynb": TAB, "gpu_02_snapshot_gnn_smoke.ipynb": GNN}
    for name, cells in books.items():
        nbf.write(build(cells), NB / name)
        print("wrote", NB / name)
    if a.execute:
        from nbclient import NotebookClient
        for name in books:
            nb = nbf.read(NB / name, as_version=4)
            NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
            errs = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
            print(name, "executed on local CPU; errors:", len(errs))
            if errs:
                sys.exit(1)


if __name__ == "__main__":
    main()
