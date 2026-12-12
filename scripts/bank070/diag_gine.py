"""gine 이 메시지 차단(nomsg)보다 낮은 이유 진단 — 저장된 체크포인트만 읽는다(재학습 없음, 9/6 까지만, 9/7~8 은 보지 않음).

  python scripts/bank070/diag_gine.py --data <012A 폴더> --out <GINE 을 저장한 --out> [--runs gine_full gine_full__nomsg]

결과: <out>/<data_version>/diag_gine.csv (실행 · 시드 · 날짜 · 창마다 한 줄)
  window      메시지에 쓴 과거 날짜 수(all = 학습 때와 같은 전체 이력)
  ap          그 날짜의 AP. day 1~4 는 학습한 날이라 높을수록 많이 외운 것, day 5 = 9/6
  edges       메시지 간선 수
  msg_in/out  대상 거래 끝점에서 본 1층 집계 크기(중앙값): 받은 간선 합 · 보낸 간선 합
읽는 법
  - day 1→5 에서 msg 가 크게 커지고, 9/6 에서 짧은 창(학습 앞부분과 비슷한 크기)이 전체 창보다 AP 가 높으면 → 합 집계의 규모 변화
  - 학습일 AP 는 nomsg 만큼 높은데 9/6 만 낮으면 → 그래프 임베딩으로 외움(과적합)
  - 학습일 AP 부터 nomsg 보다 낮으면 → 덜 배움(갱신 수 · 조기 종료)
창을 골라 성능을 올리는 용도가 아니다. 9/6 AP 는 양성 수가 적어 시드별로 흔들린다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.dl070 import train as T  # noqa: E402
from whiteeye.dl070.data import INNER_DAY, TRAIN_DAYS, load_bank070  # noqa: E402


def window(G, d: int, w):
    """최근 w 일 간선만. 엣지 특성 마지막 열 = 경과일 ÷ 10."""
    ei, ea = G.snapshot(d)
    if w is None or not ei.numel():
        return ei, ea
    k = ea[:, -1] <= w / 10 + 1e-4
    return ei[:, k], ea[k]


@torch.no_grad()
def diagnose(model, G, y, day) -> list[dict]:
    model.eval()
    size = {}
    hooks = [getattr(model, n)[0].nn.register_forward_pre_hook(lambda m, x, n=n: size.__setitem__(n, x[0].norm(dim=1)))
             for n in ("fwd", "rev") if hasattr(getattr(model, n)[0], "nn")]
    rows = []
    for d in (*TRAIN_DAYS, INNER_DAY):
        m = G.targets(d)
        s, t = G.src[m], G.dst[m]
        for w in (None, *range(1, d)):
            size.clear()
            ei, ea = window(G, d, w)
            p = model(G.x0, ei, ea, s, t, G.xt[m]).double().cpu().numpy()
            rows.append({"day": d, "window": "all" if w is None else str(w), "ap": T._ap(y[day == d], p), "pos": int(y[day == d].sum()),
                         "edges": int(ei.shape[1]), "msg_in": float(size["fwd"][t].median()) if "fwd" in size else None,
                         "msg_out": float(size["rev"][s].median()) if "rev" in size else None})
    for h in hooks:
        h.remove()
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/bank070_dl.yaml"))
    ap.add_argument("--runs", nargs="+", default=["gine_full", "gine_full__nomsg", "gine_mean_full"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-count-check", action="store_true")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load(Path(a.config).read_text("utf-8"))
    spec = {n: s for v in cfg["stages"].values() for n, s in v.items()}
    D = load_bank070(a.data, check_counts=not a.no_count_check)
    base, rows = a.out / D.data_version, []
    for n in a.runs:
        for f in sorted(base.glob(f"*/{n}_s[0-9]*/DONE")):
            seed, sp = int(f.parent.name.rsplit("_s", 1)[1]), spec[n]
            g = {**cfg["gnn"], **json.loads((f.parent / "config.json").read_text("utf-8"))["gnn"]}      # 실제로 학습한 설정
            G, _ = T.build_graph(D, D.y, sp["features"], g, a.device, sp.get("control"), seed)
            model = T.new_gnn(sp["model"], G, g)
            model.load_state_dict(torch.load(f.parent / "model.pt", map_location=a.device, weights_only=True)["model"])
            rows += [{"run": n, "seed": seed, **r} for r in diagnose(model, G, D.y, D.day)]
    if not rows:
        raise SystemExit("해당 실행이 없음")
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_csv(base / "diag_gine.csv")
    sm = df.group_by(["run", "day", "window"], maintain_order=True).agg(pl.len().alias("seeds"), pl.col("pos").first(), pl.col("ap").mean(),
                                                                        pl.col("edges").first(), pl.col("msg_in").mean(), pl.col("msg_out").mean())
    with pl.Config(tbl_rows=300, tbl_cols=20, tbl_width_chars=160, fmt_str_lengths=40, tbl_hide_dataframe_shape=True):
        print(f"은행 {D.bank} → {base / 'diag_gine.csv'}", sm, sep="\n")


if __name__ == "__main__":
    main()
