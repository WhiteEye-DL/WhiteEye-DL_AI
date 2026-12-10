"""GPU 노트북에서 쓰는 코드의 CPU 스모크 테스트 (GPU 실행 확인이 아님)."""
import torch

from whiteeye.gpu import check_versions, gpu_info, measure, run_with_oom_retry
from whiteeye.models.snapshot_train import SnapshotData, predict_days, synthetic_graph, train_snapshot_gnn


def test_snapshot_gnn_smoke_and_resume(tmp_path):
    g = synthetic_graph(n_nodes=300, n_edges=4000, n_days=6, seed=0)
    D = SnapshotData(**g, device="cpu")
    ck = str(tmp_path / "gnn.pt")
    m1 = train_snapshot_gnn(D, {"epochs": 2, "hidden": 16}, ckpt_path=ck, log=lambda *_: None)
    assert len(m1.history) == 2
    m2 = train_snapshot_gnn(D, {"epochs": 3, "hidden": 16}, ckpt_path=ck, log=lambda *_: None)  # 이어서 1에폭만
    assert [h["epoch"] for h in m2.history] == [0, 1, 2]
    s = predict_days(m2, D, [4])
    assert s[D.day == 4].std() > 0


def test_snapshot_excludes_same_and_future_days():
    g = synthetic_graph(n_nodes=100, n_edges=1000, n_days=5, seed=1)
    D = SnapshotData(**g, device="cpu")
    ei, ea = D.snapshot(3)
    assert ei.shape[1] == int((g["day"] < 3).sum()) and (ea[:, -1] > 0).all()
    ei2, _ = D.snapshot(3, window_days=1)
    assert ei2.shape[1] == int((g["day"] == 2).sum())


def test_gpu_helpers_on_cpu(tmp_path):
    info = gpu_info()
    assert "cuda_available" in info
    st = {}
    with measure("x", st):
        torch.ones(10).sum()
    assert st["x"]["device"] in ("cpu", "cuda")
    calls = []

    def fn(bs):
        calls.append(bs)
        if bs > 1024:
            raise RuntimeError("CUDA out of memory (simulated)")
        return bs
    assert run_with_oom_retry(fn, 4096, log=lambda *_: None) == (1024, 1024)
    req = tmp_path / "r.txt"
    req.write_text("pytest==0.0.1\nnot_a_pkg_xyz==1.0\n")
    assert {b["package"] for b in check_versions(req)} == {"pytest", "not_a_pkg_xyz"}


def test_output_root_env_name(monkeypatch, tmp_path):
    """문서 · 노트북 표기 WHITEEYE_OUTPUT_ROOT 가 실제로 outputs 루트를 바꾸는지 (Colab 체크포인트가 Drive 로 가야 함)."""
    from whiteeye.utils import root_dir
    monkeypatch.delenv("WHITEEYE_OUTPUTS_ROOT", raising=False)
    monkeypatch.setenv("WHITEEYE_OUTPUT_ROOT", str(tmp_path / "o"))
    assert root_dir("outputs") == tmp_path / "o"
    monkeypatch.delenv("WHITEEYE_OUTPUT_ROOT")
    monkeypatch.setenv("WHITEEYE_OUTPUTS_ROOT", str(tmp_path / "o2"))
    assert root_dir("outputs") == tmp_path / "o2"
