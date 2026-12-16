"""GINe+GAN 보정층이 왜 0에폭(보정 없음)으로 선택됐는지 저장된 모델로 잰다. 원래 실행 폴더는 읽기만 한다.

1) 생성 사례: 손실 기록, 지급 방식별 통과와 사용 수, 중복, 실제 거래와의 거리, 섞는 비율, 고정된 GINe 점수
2) 보정층: 에폭별 파라미터 변화, 보정값 분포(검증 거래의 양성·정상), ±0.8에 붙은 비율, 은행별 AP
3) 초기 기울기: 손실 항별 크기
4) 보정값을 줄여 더했을 때(배율 0~1)의 검증 AP
5) --long: 조기 종료 없이 20에폭까지 같은 조건으로 다시 학습(별도 폴더). 진단용이고 선택에 쓰지 않는다
9/7~8만 쓴다. 9/9 이후 라벨은 읽지 않는다.

사용: python gan_diag.py --study code --cache work/data/ID --run runs/ID --controls controls --out gan_diag --seeds 42 43 --long
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

p = argparse.ArgumentParser()
for name in ("study", "cache", "run", "controls", "out"):
    p.add_argument("--" + name, type=Path, required=True)
p.add_argument("--seeds", type=int, nargs="+", required=True)
p.add_argument("--long", action="store_true")
a = p.parse_args()
sys.dont_write_bytecode = True
sys.path.insert(0, str(a.study.resolve()))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from sklearn.metrics import average_precision_score as ap  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402
from experiments.bank_detection.storage import read_json  # noqa: E402
from whiteeye_all_bank import augment as A, data as D, run as R  # noqa: E402
from whiteeye_all_bank.epoch_report import train_ap_probe  # noqa: E402

data, config = D.BankViews(a.cache), read_json(a.run / "config.json")
args = SimpleNamespace(**config)
pay_names = data.manifest["vocabulary"]["payment_format"]
name = lambda c: pay_names[c - 1] if 0 < c <= len(pay_names) else str(c)  # noqa: E731
q = lambda v: [round(float(x), 4) for x in np.quantile(v, [.05, .25, .5, .75, .95])] if len(v) else None  # noqa: E731
out = {}
for seed in a.seeds:
    gine, gan = a.run / f"seed_{seed}/gine", a.run / f"seed_{seed}/gine_gan"
    net = R.GNN(data, "gine", args, seed, torch.device("cpu"))
    net.model.load_state_dict(torch.load(gine / "best.pt", map_location="cpu", weights_only=True))
    store = next((gan / "embeddings").iterdir())
    emb = lambda rows: A.cached_embeddings(net, data, rows, store)  # noqa: E731  저장된 벡터를 읽기만 한다
    rows = A.embedding_training_rows(data, args.head_negatives, seed)
    X, y, pay = emb(rows), data.a["y"][rows].astype(bool), data.a["category"][rows, -1]
    head = A.ConservativeHead(net.model.classifier)
    w, b = head.weight.numpy(), float(head.bias)
    S = A.PositiveSupport(data, rows, X, w, b)
    with np.load(gan / "generated.npz") as z:
        G, gp = z["vectors"], z["payment"]
    info = read_json(gan / "generation.json")
    r = out[seed] = {"generation": {k: info[k] for k in ("anchors", "proposed", "passed_support", "used")}}
    r["generation"]["pass_rate"] = round(info["passed_support"] / info["proposed"], 3)
    r["generation"]["loss_first_last(생성기, 판별기)"] = [info["history"][0]["loss"], info["history"][-1]["loss"]]
    st = torch.load(sorted((gan / "gan_models_by_epoch").glob("*.pt"))[-1], map_location="cpu", weights_only=True)
    gen = torch.nn.Sequential(torch.nn.Linear(S.width + S.conditions + 16, 64), torch.nn.LeakyReLU(.2), torch.nn.Linear(64, 4))
    gen.load_state_dict(st["generator"])
    torch.manual_seed(1)
    idx = np.random.default_rng(1).choice(len(S.real), 4000, p=S.probability)
    with torch.no_grad():
        h, n, c = S.pair_tensors(idx, "cpu")
        mix = gen(torch.cat((h, c, torch.randn(len(h), 16)), 1)).softmax(1).numpy()
        mix2 = gen(torch.cat((h, c, torch.randn(len(h), 16)), 1)).softmax(1).numpy()
    r["generation"]["섞는 비율 평균(이웃 4개)"] = mix.mean(0).round(3).tolist()
    r["generation"]["섞는 비율 최댓값 분위"] = q(mix.max(1))
    r["generation"]["잡음만 바꿨을 때 비율 차이 분위"] = q(np.abs(mix - mix2).max(1))
    r["by_payment"] = {}
    for code in np.unique(S.pay):
        g, p_, ng = G[gp == code], X[y & (pay == code)], X[~y & (pay == code)]
        ce, sc, rad, *_ = S.groups[int(code)]
        sg, sp = (g - ce) / sc, (p_ - ce) / sc
        uniq = np.unique(np.round(sp, 5), axis=0)
        dg = NearestNeighbors(n_neighbors=2).fit(sg).kneighbors(sg)[0][:, 1] if len(g) > 2 else np.array([])
        dr = NearestNeighbors(n_neighbors=2).fit(uniq).kneighbors(uniq)[0][:, 1]
        dgr = NearestNeighbors(n_neighbors=1).fit(uniq).kneighbors(sg)[0][:, 0] if len(g) else np.array([])
        r["by_payment"][f"{code}:{name(code)}"] = {
            "학습 양성 관측": int((y & (pay == code)).sum()), "출발 거래": int((S.pay == code).sum()), "생성 사용": int(len(g)),
            "생성 중복(같은 벡터)": int(len(g) - len(np.unique(np.round(g, 5), axis=0))),
            "생성끼리 최근접 거리": q(dg), "실제끼리 최근접 거리": q(dr), "생성-실제 거리": q(dgr), "허용 거리": round(float(rad), 3),
            "분산 비(생성/실제, 중앙값)": round(float(np.median(g.std(0) / np.maximum(p_.std(0), 1e-6))), 3) if len(g) > 2 else None,
            "GINe 점수 실제 양성": q(p_ @ w + b), "GINe 점수 생성": q(g @ w + b), "GINe 점수 정상 상위5%선": round(float(np.quantile(ng @ w + b, .95)), 3)}
    val = {bank: s["dev"] for bank, s in data.targets.items()}
    V = {bank: emb(v) for bank, v in val.items()}
    Y = {bank: data.a["y"][v].astype(bool) for bank, v in val.items()}
    start = torch.load(gan / "models_by_epoch/epoch_000.pt", map_location="cpu", weights_only=True)

    def epochs(folder):
        table = []
        for f in sorted((folder / "models_by_epoch").glob("epoch_*.pt")):
            state = torch.load(f, map_location="cpu", weights_only=True)
            head.load_state_dict(state)
            row = {"epoch": int(f.stem[-3:]), "파라미터 변화": round(float(sum((state[k] - start[k]).square().sum() for k in state if k.startswith("delta")).sqrt()), 3)}
            with torch.no_grad():
                score = {}
                for bank in V:
                    s, k = (t.numpy() for t in head(torch.as_tensor(V[bank])))
                    score[bank] = (s - k, k)
                    t = Y[bank]
                    row[bank] = {"AP": round(float(ap(t, s)), 5), "보정 양성": q(k[t]), "보정 정상": q(k[~t]), "정상 중 |보정|>0.75": round(float((np.abs(k[~t]) > .75).mean()), 3),
                                 "AP(배율 .1 .25 .5)": [round(float(ap(t, score[bank][0] + m * k)), 5) for m in (.1, .25, .5)]}
                k = head(torch.as_tensor(X))[1].numpy()
                row["학습 보정(양성, 정상, 생성) 중앙값"] = [round(float(np.median(v)), 3) for v in (k[y], k[~y], head(torch.as_tensor(G))[1].numpy())]
            row["AP 평균"] = round(float(np.mean([row[x]["AP"] for x in V])), 5)
            table.append(row)
        return table

    r["head"] = {arm: epochs(gan if arm == "gan" else a.controls / f"seed_{seed}/{arm}") for arm in ("gan", "head_only", "copy", "interp")}
    # 첫 갱신 묶음에서 손실 항별 기울기(마지막 층). 0 초기화라 첫 단계는 마지막 층만 움직인다
    head.load_state_dict(start)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    pw = data.a["weight"][rows[pos]].astype(float)
    rng = np.random.default_rng([seed, 0, 0])
    tp, ch = rng.choice(pos, 16, p=pw / pw.sum()), rng.integers(len(G), size=8)
    ns = X[neg] @ w + b
    hard = {c: neg[(pay[neg] == c)][ns[pay[neg] == c] >= np.quantile(ns[pay[neg] == c], .9)] for c in np.unique(gp)}
    tn = np.r_[rng.choice(neg, 128), np.concatenate([rng.choice(hard[c], 16) for c in gp[ch]])]
    base, corr = head(torch.as_tensor(X[np.r_[tn, tp]]))
    fake = head(torch.as_tensor(G[ch]))[0]
    parts = {"실제 거래 분류": F.binary_cross_entropy_with_logits(base, torch.cat((torch.zeros(256), torch.ones(16)))),
             "생성 사례 순위(.15배)": .15 * F.softplus(base[128:256].reshape(8, 16) - fake[:, None] + .15).mean()}
    r["첫 단계 기울기 크기"] = {}
    for k, v in parts.items():
        g = torch.autograd.grad(v, [head.delta[-1].weight, head.delta[-1].bias], retain_graph=True)
        r["첫 단계 기울기 크기"][k] = {"손실": round(float(v), 4), "가중치": round(float(g[0].norm()), 4), "절편": round(float(g[1]), 4)}
    if a.long:
        folder = a.out / f"seed_{seed}/no_stop"
        real = A.generate, A.cached_embeddings
        A.generate = lambda *x, **y_: (G, gp)
        orig = A.cached_embeddings
        A.cached_embeddings = lambda n, d, rws, place: orig(n, d, rws, store)
        long = SimpleNamespace(**{**config, "patience": 99, "head_epochs": 20})
        A.train_gan_head(net, data, folder, gine, long, seed, torch.device("cpu"), train_ap_probe(data, args.train_ap_size)[0])
        A.generate, A.cached_embeddings = real
        r["head"]["gan_조기종료 없음"] = epochs(folder)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "gan_diag.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE", seed, flush=True)
