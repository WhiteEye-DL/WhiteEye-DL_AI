"""노드 초기값이 상수인 [h_src, h_dst, x] 엣지 분류기가 구별할 수 없는 것 — 반례 그래프로 확인.

"같다" 시험은 한계를 고정해 두는 시험이다. 쌍 정보 · 계좌 표시를 넣어 구조를 고치면 깨져야 하고, 그때 이 시험을 바꾼다.
"""
from __future__ import annotations

import pytest
import torch

from whiteeye.dl070.pyg_models import build_gnn

KINDS = ["gine", "gine_mean", "gat_pyg", "pna_pyg"]
CFG = {"hidden": 16, "layers": 2, "gat": {"heads": 4},
       "pna": {"aggregators": ["mean", "min", "max", "std"], "scalers": ["identity", "amplification", "attenuation"], "towers": 1}}
X = torch.tensor([[.7, -1.]])                                  # 모든 비교에서 대상 거래 자체 특성은 같다
# 보내는 계좌 0 · 1 · 2, 받는 계좌 3 · 4 · 5. 모든 계좌가 정확히 2건씩 주고받는다
REPEAT = torch.tensor([[0, 0, 1, 1, 2, 2], [3, 3, 4, 4, 5, 5]])        # 같은 상대와 두 번씩
SPREAD = torch.tensor([[0, 0, 1, 1, 2, 2], [3, 4, 4, 5, 5, 3]])        # 서로 다른 두 상대와 한 번씩


def model(kind, seed=0, layers=2):
    torch.manual_seed(seed)
    return build_gnn(kind, 3, 2, {**CFG, "layers": layers}, REPEAT, 6).eval()


def logit(m, ei, s, t, ea=None, n=6):
    ea = torch.tensor([[.5, 1., -1.]]).repeat(ei.shape[1], 1) if ea is None else ea
    with torch.no_grad():
        return float(m(torch.ones(n, 1), ei, ea, torch.tensor([s]), torch.tensor([t]), X))


@pytest.mark.parametrize("layers", [1, 2, 4])
@pytest.mark.parametrize("kind", KINDS)
def test_pair_count_and_unique_counterparties_are_invisible(kind, layers):
    """0→3 의 과거 거래 2건 · 1건 · 0건, 계좌 3 의 고유 상대 1명 · 2명인데 점수가 모두 같다. 층을 늘려도 같다."""
    for seed in range(3):
        m = model(kind, seed, layers)
        v = [logit(m, REPEAT, 0, 3),      # 쌍 2건, 수취 계좌 고유 상대 1
             logit(m, SPREAD, 0, 3),      # 쌍 1건, 고유 상대 2
             logit(m, SPREAD, 0, 5),      # 쌍 0건, 고유 상대 2
             logit(m, REPEAT, 0, 4)]      # 쌍 0건, 고유 상대 1 — 첫 줄과 그래프까지 같고 수취 계좌만 다르다
        assert max(v) - min(v) < 1e-5, v


@pytest.mark.parametrize("kind", KINDS)
def test_only_total_counts_are_visible(kind):
    """계좌별 총 건수는 합(gine) · 차수 배율(pna)이 있을 때만 보인다. 평균 집계와 어텐션(가중치 합 1)에서는 건수도 사라진다."""
    m = model(kind)
    one = torch.tensor([[0, 1, 2], [3, 4, 5]])
    d = abs(logit(m, one, 0, 3) - logit(m, REPEAT, 0, 3))
    assert (d > 1e-3) is (kind in ("gine", "pna_pyg")), d


@pytest.mark.parametrize("kind", KINDS)
def test_edge_features_can_break_the_tie(kind):
    """엣지 특성이 계좌마다 다르면 같은 그래프라도 값이 갈린다 → 실제 데이터에서 완전히 같지는 않다(쌍을 직접 세는 것은 아님)."""
    m = model(kind)
    ea = torch.randn(6, 3, generator=torch.Generator().manual_seed(0))
    assert abs(logit(m, REPEAT, 0, 3, ea) - logit(m, REPEAT, 0, 4, ea)) > 1e-3


@pytest.mark.parametrize("kind", KINDS)
def test_received_and_sent_history(kind):
    """고리 0→1→0: 계좌 0 은 A 를 보내고 B 를 받는다, 계좌 1 은 반대. gat_pyg 는 초기값에서 보낸 평균과 받은 평균을 그냥 더하고
    어텐션은 엣지를 값에 싣지 않아 둘을 구별하지 못한다. 나머지는 구별한다."""
    m = model(kind)
    ei, ea = torch.tensor([[0, 1], [1, 0]]), torch.tensor([[3., 0., -1.], [-2., 1., 0.]])
    with torch.no_grad():
        h = m.embed(torch.ones(2, 1), ei, ea)
    d = float((h[0] - h[1]).abs().max())
    assert (d > 1e-3) is (kind != "gat_pyg"), d


@pytest.mark.parametrize("kind", KINDS)
def test_target_edge_is_not_marked_in_the_graph(kind):
    """같은 거래를 대상이면서 메시지에도 넣으면 값이 달라진다(= 넣으면 정보가 새는 구조). 학습 코드는 이전 날짜 간선만 넣어 이를 막고
    (tests/test_bank070_dl.py::test_same_day_edges_not_in_message_graph), 대상 거래의 양 끝 계좌는 그래프에 표시되지 않는다."""
    m = model(kind)
    both = torch.cat([REPEAT, torch.tensor([[0], [4]])], 1)
    ea = torch.tensor([[.5, 1., -1.]]).repeat(7, 1)
    ea[-1] = torch.tensor([3., -2., 1.])
    assert abs(logit(m, REPEAT, 0, 4, ea[:6]) - logit(m, both, 0, 4, ea)) > 1e-3
    with torch.no_grad():                                      # 임베딩은 어떤 거래를 묻는지와 무관하다(대상마다 다시 계산하지 않음)
        h = m.embed(torch.ones(6, 1), REPEAT, ea[:6])
    torch.testing.assert_close(h[0], h[1], atol=1e-6, rtol=1e-5)


def test_gine_sum_saturates_for_hub_accounts():
    """합 집계라도 바로 뒤 LayerNorm 이 크기를 없앤다. 수취 건수를 두 배로 늘린 변화가 10→20건에서는 보이고 1만→2만 건에서는 사라진다."""
    few = many = 0.0
    for seed in range(5):
        m, h = model("gine", seed), {}
        for k in (10, 20, 10000, 20000):                       # 계좌 0 이 서로 다른 k 계좌에게서 똑같은 거래를 한 건씩 받음
            ei = torch.stack([torch.arange(1, k + 1), torch.zeros(k, dtype=torch.long)])
            with torch.no_grad():
                h[k] = m.embed(torch.ones(k + 1, 1), ei, torch.tensor([[.5, 1., -1.]]).repeat(k, 1))[0]
        few, many = few + float((h[20] - h[10]).norm()) / 5, many + float((h[20000] - h[10000]).norm()) / 5
    assert few > 20 * many, (few, many)
