"""070 A 임시 전처리(whiteeye.data.bank070) — 작은 가짜 데이터로 규칙만 확인한다."""
import datetime as dt

import polars as pl
import pytest

from whiteeye.data import bank070 as B

RATES = pl.DataFrame({"currency": ["US Dollar", "Euro"], "usd_per_unit": [1.0, 2.0]})
H = "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering"
ROWS = [  # 날짜 · 보낸 은행 · 계좌 · 받은 은행 · 계좌 · 금액 · 통화 · 지급 방식 · 라벨
    ("2022/09/01 10:00", "070", "A", "012", "X", 10, "US Dollar", "Wire", 0),
    ("2022/09/02 10:00", "012", "X", "0012", "X", 99, "US Dollar", "Cheque", 1),    # 070 비관여
    ("2022/09/02 10:00", "070", "A", "012", "X", 20, "US Dollar", "Cheque", 0),
    ("2022/09/02 10:00", "070", "A", "012", "Y", 30, "US Dollar", "Cheque", 1),     # 같은 분
    ("2022/09/03 09:00", "012", "X", "070", "A", 5, "US Dollar", "Cash", 0),
    ("2022/09/05 09:00", "070", "A", "0012", "X", 7, "US Dollar", "Cash", 0),       # 계좌번호가 같은 다른 은행
    ("2022/09/08 09:00", "070", "B", "012", "X", 7, "Euro", "Bitcoin", 0),          # 학습일에 없던 범주
    ("2022/09/09 09:00", "070", "A", "012", "X", 7, "US Dollar", "Cheque", 1),      # Test 날짜
]


@pytest.fixture
def csv(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("\n".join([H] + [f"{t},{fb},{fa},{tb},{ta},{a},{c},{a},{c},{f},{y}" for t, fb, fa, tb, ta, a, c, f, y in ROWS]) + "\n", "utf-8")
    return p


def make(tx):
    nodes = B.build_nodes(tx, "070")
    return B.build_base(tx, nodes, RATES, B.fit_vocab(tx))


def test_filter_first_by_string_and_drop_test_days(csv):
    tx = B.load_bank_raw(csv, "070")
    assert tx["tx_id"].to_list() == [0, 2, 3, 4, 5, 6]      # 원본 행 순번 유지, 070 비관여 · day 8 제외
    assert tx["day"].max() == 7
    with pytest.raises(ValueError):
        B.load_bank_raw(csv, 70)


def test_strict_prior_unknown_codes_and_unseen(csv):
    tx = B.load_bank_raw(csv, "070")
    b = make(tx)
    f = B.build_features(b, "070")
    g = {r["tx_id"]: r for r in f.to_dicts()}
    assert g[2]["src_out_cnt"] == 1 and g[3]["src_out_cnt"] == 1          # 같은 분 거래는 서로 보지 않음
    assert g[2]["dst_in_cnt"] == 1 and g[3]["dst_in_cnt"] is None         # 타행 새 계좌: 0 이 아니라 null
    assert g[3]["dst_full_view"] == 0 and g[3]["dst_snap_seen"] == 0 and g[3]["dst_is_new"] == 1
    assert g[5]["dst_in_cnt"] is None                                     # 0012:X 는 012:X 와 다른 계좌
    assert g[4]["pair_cnt"] == 0 and g[4]["pair_rev_cnt"] == 2            # 거래쌍은 전부 보이므로 0 유지
    assert g[6]["src_out_cnt"] == 0                                       # 자기 계좌의 0 은 진짜 0
    assert g[0]["payment_format_code"] == -1 and g[6]["payment_format_code"] == -1   # 9/1 · 9/8 에만 나온 범주
    assert g[6]["payment_currency_code"] == -1
    assert "is_laundering" not in f.columns
    back = B.to_env_b_definition(f)
    ref = B.build_features(b, "070", hide_unseen=False)
    assert back.equals(ref)


def test_future_rows_do_not_change_past(csv):
    tx = B.load_bank_raw(csv, "070")
    full = B.build_features(make(tx), "070").filter(pl.col("day") <= 4)
    cut = B.build_features(make(tx.filter(pl.col("day") <= 4)), "070")
    assert full.equals(cut)


def test_rejects_non_bank_rows(csv):
    tx = B.load_bank_raw(csv, "070").with_columns(pl.lit("012").alias("from_bank"))
    with pytest.raises(ValueError):
        B.build_features(make(tx), "070")


def test_feature_groups_disjoint(csv):
    f = B.build_features(make(B.load_bank_raw(csv, "070")), "070")
    g = B.feature_groups(f.columns)
    flat = sum(g.values(), [])
    assert len(flat) == len(set(flat)) and set(flat) | set(B.META) == set(f.columns)
    assert len(g["hist"]) == 40 and len(g["rel"]) == 23
