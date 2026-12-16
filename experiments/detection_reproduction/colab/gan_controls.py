"""GINe+GAN 대조 실험. 이미 끝난 GINe 와 GINe+GAN 을 받아 보정층만 다시 학습한다. 원래 실행 폴더에는 쓰지 않는다.

A(GINe)와 C(GINe+GAN)는 원래 실행의 결과를 쓴다. 여기서 만드는 것은 B 와 D 다. 네 가지 모두 같은 시드의 같은 GINe 를 쓴다.
  check      : C 를 저장된 생성 사례로 다시 학습. 원래 기록과 같아야 한다(이 코드가 원래 조건을 지키는지 확인)
  head_only  : B. 보정층은 있지만 생성 사례를 쓰지 않음. 순위 손실만 0 으로 하고 실제 거래의 추출은 C 와 같다
  copy       : D-1. 생성 사례 대신 실제 자금세탁 거래를 그대로 복제. 개수와 지급 방식 구성은 C 와 같다
  interp     : D-2. 생성기 대신 무작위 비율로 섞음. 섞는 식, 거르는 기준, 고르는 기준, 최대 개수는 C 와 같다
C 와 B 의 차이 = 생성 사례를 더한 효과, C 와 D 의 차이 = 생성기를 학습한 효과.
보정 0에폭이 최고면 보정층을 쓰지 않는다(GINe 와 같은 점수). 이때는 best_epoch 가 0 으로 남는다.

사용: python gan_controls.py --study <코드> --cache <로컬 특성 폴더> --run <runs/ID> --out <결과 폴더> --seeds 42 --arms check head_only copy interp
"""
import argparse
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--study", type=Path, required=True)
p.add_argument("--cache", type=Path, required=True, help="manifest.json 이 있는 특성 폴더")
p.add_argument("--run", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--seeds", type=int, nargs="+", required=True)
p.add_argument("--arms", nargs="+", default=["check", "head_only", "copy", "interp"], choices=("check", "head_only", "copy", "interp"))
p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
a = p.parse_args()
sys.dont_write_bytecode = True
sys.path.insert(0, str(a.study.resolve()))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from experiments.bank_detection.storage import checksum, read_json, save_json  # noqa: E402
from whiteeye_all_bank import augment as A, data as D, run as R  # noqa: E402
from whiteeye_all_bank.epoch_report import train_ap_probe, write_epoch_report  # noqa: E402


class NoRank:
    """augment 안에서 softplus 는 순위 손실에만 쓰인다. 값과 기울기를 0 으로 만든다."""
    softplus = staticmethod(lambda x: x * 0)

    def __getattr__(self, name):
        return getattr(F, name)


def saved(folder):
    with np.load(folder / "generated.npz", allow_pickle=False) as z:
        return z["vectors"], z["payment"]


def copies(support, weight, bias, seed, payment):
    """C 의 생성 사례마다 같은 지급 방식의 실제 거래를 하나씩. 뽑는 확률은 C 의 출발 거래와 같다."""
    rng, rows = np.random.default_rng([seed, 5101]), np.empty(len(payment), dtype=np.int64)
    for code in np.unique(payment):
        m, pool = payment == code, np.flatnonzero(support.pay == code)
        q = support.probability[pool]
        rows[m] = rng.choice(pool, int(m.sum()), p=q / q.sum())
    return support.real[rows].astype(np.float32), payment


def interpolate(support, weight, bias, seed):
    """augment.generate 의 마지막 부분과 같고, 생성기의 비율 대신 무작위 비율을 쓴다."""
    target, rng = max(1, len(support.real) // 2), np.random.default_rng([seed, 5102])
    index = rng.choice(len(support.real), size=target * 12, p=support.probability)
    home, near, _ = support.pair_tensors(index, "cpu")
    ratio = rng.dirichlet(np.ones(4), size=len(index)).astype(np.float32)
    proposed = (.35 * home.numpy() + .65 * (near.numpy() * ratio[:, :, None]).sum(1)) * support.scale[index] + support.center[index]
    survivors = np.flatnonzero(support.filter(proposed, index))
    if len(survivors) > target:
        hard = 1. / (.25 + np.abs(proposed @ weight + bias - support.cutoff[index])[survivors])
        survivors = rng.choice(survivors, target, replace=False, p=hard / hard.sum())
    return proposed[survivors].astype(np.float32), support.pay[index[survivors]]


def main():
    config, data = read_json(a.run / "config.json"), D.BankViews(a.cache)
    if data.manifest["data_id"] != config["data_id"] or R.source_id() != config["source"]:
        raise SystemExit("학습에 쓴 입력이나 코드와 다름")
    if a.out.resolve().is_relative_to(a.run.resolve()):
        raise SystemExit("--out 은 원래 실행 폴더 밖에 둔다")
    args, device = SimpleNamespace(**config), torch.device(a.device)
    probe, probe_record = train_ap_probe(data, args.train_ap_size)
    for seed in a.seeds:
        gine, gan = a.run / f"seed_{seed}" / "gine", a.run / f"seed_{seed}" / "gine_gan"
        if not (gan / "training.json").is_file():
            raise SystemExit(f"시드 {seed}: GINe+GAN 이 아직 끝나지 않음")
        if read_json(gan / "encoder.json")["checkpoint_sha256"] != checksum(gine / "best.pt"):
            raise SystemExit(f"시드 {seed}: 보정층의 바탕 GINe 가 다름")
        network = R.GNN(data, "gine", args, seed, device)
        network.model.load_state_dict(torch.load(gine / "best.pt", map_location="cpu", weights_only=True))
        vectors, payment = saved(gan)
        work = a.out / f"seed_{seed}"
        if not (work / "embeddings").is_dir() and (gan / "embeddings").is_dir():       # 벡터는 C 와 같으므로 다시 계산하지 않는다
            shutil.copytree(gan / "embeddings", work / "embeddings.tmp", dirs_exist_ok=True)
            (work / "embeddings.tmp").rename(work / "embeddings")
        original = A.cached_embeddings
        A.cached_embeddings = lambda n, d, rows, folder: original(n, d, rows, work / "embeddings" / folder.name)
        for arm in a.arms:
            folder, note = work / arm, {}

            def make(support, weight, bias, place, epochs, s, dev, save_epochs=False, arm=arm, note=note):
                got = (copies(support, weight, bias, s, payment) if arm == "copy" else interpolate(support, weight, bias, s) if arm == "interp" else (vectors, payment))
                note.update(arm=arm, in_loss=arm != "head_only", used=len(got[0]), by_payment={str(int(k)): int(v) for k, v in zip(*np.unique(got[1], return_counts=True))})
                return got

            real_generate, A.generate, A.F = A.generate, make, NoRank() if arm == "head_only" else F
            try:
                predict = A.train_gan_head(network, data, folder, gine, args, seed, device, probe)
            finally:
                A.generate, A.F = real_generate, F
            if note:
                save_json(folder / "control.json", note)
            write_epoch_report(folder, seed, "gine_gan", probe_record)
            D_results = R.record(data, predict, folder, args.k, seed, f"control_{arm}")
            R.atomic(folder / "results.csv", R.pl.DataFrame(D_results).write_csv)
            record = read_json(folder / "training.json")
            print(f"시드 {seed} {arm}: 최고 {record['best_epoch']}에폭, 추가 사례 {0 if arm == 'head_only' else note.get('used', '이미 끝남')}", flush=True)
            if arm == "check":
                want = read_json(gan / "training.json")
                gap = max((abs(x["validation"][0] - y["validation"][0]) for x, y in zip(want["history"], record["history"])), default=9.)
                same = len(want["history"]) == len(record["history"]) and want["best_epoch"] == record["best_epoch"]
                print(f"CHECK 시드 {seed}: 에폭 수와 최고 에폭 {'같음' if same else '다름'}, 검증 AP 최대 차이 {gap:.1e}", flush=True)
                if not same or gap > 1e-4:
                    raise SystemExit("원래 GINe+GAN 이 재현되지 않음. 대조 실험을 멈춤")
        A.cached_embeddings = original
    print("CONTROLS_DONE", flush=True)


if __name__ == "__main__":
    main()
