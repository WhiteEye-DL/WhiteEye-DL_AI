"""BE 070 빌드 입력 생성(scripts/bank070/make_be_input.py) — 작은 합성 CSV."""
import importlib.util
import json
from pathlib import Path

import polars as pl
import pytest

from whiteeye.data.io import RAW_COLUMNS

_spec = importlib.util.spec_from_file_location("make_be_input", Path(__file__).parents[1] / "scripts/bank070/make_be_input.py")
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def row(ts, fb, tb, usd, cur="US Dollar", fa="A1", ta="B1", recv=None, rcur=None, y=0):
    return f"2022/{ts},{fb},{fa},{tb},{ta},{recv or usd},{rcur or cur},{usd},{cur},Cheque,{y}"


ROWS = [
    row("09/01 00:10", "070", "0012", 10, y=1),                          # 0 이력
    row("09/03 00:10", "012", "011", 100, "Euro", recv=200, rcur="US Dollar"),   # 1 타행 환율 거래: 1 Euro = 2 USD
    row("09/03 00:20", "0070", "011", 10),                               # 2 0070 은 다른 은행
    row("09/06 00:10", "011", "070", 10),                                # 3 9/6 070 거래
    row("09/06 00:20", "012", "011", 100, "Euro", recv=900, rcur="US Dollar"),   # 4 9/6 환율은 쓰지 않음
    row("09/07 01:00", "070", "011", 50),                                # 5
    row("09/07 02:00", "011", "070", 30, "Euro"),                        # 6 = 60 USD → 1위
    row("09/07 03:00", "070", "070", 50),                                # 7 = 5번과 동점
    row("09/07 04:00", "0070", "012", 999),                              # 8 다른 은행
    row("09/08 23:59", "070", "012", 5, y=1),                            # 9
    row("09/09 00:00", "070", "012", 5),                                 # 10 9/9 는 넣지 않음
]


@pytest.fixture
def raw(tmp_path):
    p = tmp_path / "trans.csv"
    p.write_text("\n".join([",".join(RAW_COLUMNS), *ROWS]) + "\n", "utf-8")
    return p


def scores(tmp_path, ids=(5, 6, 7, 9), vals=None, **extra):
    p = tmp_path / "s.parquet"
    pl.DataFrame({"tx_id": list(ids), "score": list(vals or [0.5] * len(ids)), **extra}).write_parquet(p)
    return p


def run(raw, out, *args):
    m.main(["--raw", str(raw), "--out", str(out), *map(str, args)])


def test_transactions_are_bank_string_only_without_labels(raw, tmp_path):
    run(raw, tmp_path / "o", "--demo-score", "amount")
    t = pl.read_parquet(tmp_path / "o/transactions.parquet")
    assert t["tx_id"].to_list() == [0, 3, 5, 6, 7, 9]
    assert t.columns == m.TX_COLS
    assert t["from_bank"].to_list() == ["070", "011", "070", "011", "070", "070"] and t["to_bank"][0] == "0012"
    assert t["from_bank_id"].to_list() == [70, 11, 70, 11, 70, 70] and t["to_bank_id"][0] == 12
    assert t["event_time"][0] == "2022-09-01T00:10:00" and t["event_time"][-1] == "2022-09-08T23:59:00"


def test_usd_uses_only_sep_2_to_5_rates(raw, tmp_path):
    run(raw, tmp_path / "o", "--demo-score", "amount")
    t = pl.read_parquet(tmp_path / "o/transactions.parquet")
    assert t.filter(pl.col("tx_id") == 6)["amount_usd_est"][0] == pytest.approx(60, rel=1e-5)


def test_demo_rank_and_note(raw, tmp_path):
    run(raw, tmp_path / "o", "--demo-score", "amount")
    s = pl.read_parquet(tmp_path / "o/scores.parquet")
    assert dict(zip(s["tx_id"], s["rank_in_day"])) == {6: 1, 5: 2, 7: 3, 9: 1}      # 동점은 tx_id 작은 순
    assert s.columns == ["tx_id", "day", "score_raw", "rank_in_day", "model_run_id"]
    assert set(s["day"]) == {"2022-09-07", "2022-09-08"}
    card = json.loads((tmp_path / "o/model_card.json").read_text("utf-8"))
    assert "시연 연결용 임시 점수 — 모델 결과 아님" in card["note"] and card["train_period"] is None
    assert card["model_run_id"] == s["model_run_id"][0] and "wk1212" in card["data_version"] and card["status"] == "preliminary"
    r = pl.read_parquet(tmp_path / "o/rule_hits.parquet")
    assert r.is_empty() and {"tx_id", "rule_id", "reason_text"} <= set(r.columns)


def test_model_scores(raw, tmp_path):
    p = scores(tmp_path, (9, 7, 6, 5), (0.1, 0.9, 0.2, 0.9))
    run(raw, tmp_path / "o", "--scores", p, "--model-run-id", "gnn-s42", "--model-name", "GNN")
    s = pl.read_parquet(tmp_path / "o/scores.parquet")
    assert dict(zip(s["tx_id"], s["rank_in_day"])) == {5: 1, 7: 2, 6: 3, 9: 1}
    card = json.loads((tmp_path / "o/model_card.json").read_text("utf-8"))
    assert "시연" not in card["note"] and "공식 결과 아님" in card["note"]


def test_scores_before_sep_7_are_dropped_with_notice(raw, tmp_path, capsys):
    p = scores(tmp_path, (3, 5, 6, 7, 9))
    run(raw, tmp_path / "o", "--scores", p, "--model-run-id", "x", "--model-name", "x")
    assert pl.read_parquet(tmp_path / "o/scores.parquet")["tx_id"].to_list() == [5, 6, 7, 9]
    assert "점수 1건은 빼고" in capsys.readouterr().out


@pytest.mark.parametrize("kw, word", [
    (dict(ids=(5, 6, 7)), "점수 없음 1건"),
    (dict(ids=(5, 6, 7, 9, 8)), "후보 밖 tx_id 1건"),
    (dict(ids=(5, 6, 7, 9, 10)), "후보 밖 tx_id 1건"),
    (dict(ids=(5, 5, 6, 7, 9)), "중복"),
    (dict(vals=(1.0, 2.0, float("nan"), 3.0)), "NaN"),
    (dict(vals=(1.0, 2.0, float("inf"), 3.0)), "무한대"),
    (dict(is_laundering=[0, 0, 0, 1]), "금지 열"),
])
def test_wrong_scores_stop_before_writing(raw, tmp_path, kw, word):
    with pytest.raises(SystemExit, match=word):
        run(raw, tmp_path / "o", "--scores", scores(tmp_path, **kw), "--model-run-id", "x", "--model-name", "x")
    assert not (tmp_path / "o").exists()


def test_argument_errors_are_plain_korean(raw, tmp_path):
    o = tmp_path / "o"
    with pytest.raises(SystemExit, match="--demo-score amount"):
        run(raw, o)
    with pytest.raises(SystemExit, match="--model-run-id"):
        run(raw, o, "--scores", scores(tmp_path))
    with pytest.raises(SystemExit, match="영문"):
        run(raw, o, "--scores", scores(tmp_path), "--model-run-id", "모델 1", "--model-name", "x")
    with pytest.raises(SystemExit, match="찾을 수 없습니다"):
        run(tmp_path / "없음.csv", o, "--demo-score", "amount")
    with pytest.raises(SystemExit, match="앞자리 0"):
        run(raw, o, "--demo-score", "amount", "--bank", "70")
    with pytest.raises(SystemExit, match="읽을 수 없습니다"):
        run(raw, o, "--scores", raw, "--model-run-id", "x", "--model-name", "x")
    assert not o.exists()


def test_wrong_or_cut_csv(raw, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", "utf-8")
    with pytest.raises(SystemExit, match="헤더"):
        run(bad, tmp_path / "o", "--demo-score", "amount")
    bad.write_text("\n".join([",".join(RAW_COLUMNS), *ROWS[:8]]) + "\n", "utf-8")
    with pytest.raises(SystemExit, match="9/8 거래가 없습니다"):
        run(bad, tmp_path / "o", "--demo-score", "amount")


def test_never_overwrites(raw, tmp_path):
    o = tmp_path / "o"
    o.mkdir()
    (o / "keep.txt").write_text("x")
    with pytest.raises(SystemExit, match="덮어쓰지"):
        run(raw, o, "--demo-score", "amount")
    assert [p.name for p in o.iterdir()] == ["keep.txt"]


def test_days_option_moves_score_day_and_keeps_history(raw, tmp_path):
    run(raw, tmp_path / "o", "--demo-score", "amount", "--days", "2022-09-09")
    t = pl.read_parquet(tmp_path / "o/transactions.parquet")
    assert t["tx_id"].to_list() == [0, 3, 5, 6, 7, 9, 10]                 # 9/1부터 9/9까지, 9/9 뒤는 없음
    s = pl.read_parquet(tmp_path / "o/scores.parquet")
    assert s["tx_id"].to_list() == [10] and s["day"].to_list() == ["2022-09-09"] and s["rank_in_day"].to_list() == [1]


def test_days_option_scores_must_cover_only_those_days(raw, tmp_path, capsys):
    p = scores(tmp_path, (5, 6, 7, 9, 10))                                # 9/7 · 9/8 점수는 앞날이라 빼고 씀
    run(raw, tmp_path / "o", "--scores", p, "--model-run-id", "x", "--model-name", "x", "--days", "2022-09-09")
    assert pl.read_parquet(tmp_path / "o/scores.parquet")["tx_id"].to_list() == [10]
    assert "9/9 앞의 070 거래 점수 4건은 빼고" in capsys.readouterr().out


@pytest.mark.parametrize("days, word", [("9/9", "2022-09-09처럼"), ("2022-09-01", "사이여야"),
                                        ("2022-09-19", "사이여야"), ("2022-09-09,2022-09-09", "겹칩니다")])
def test_days_option_errors(raw, tmp_path, days, word):
    with pytest.raises(SystemExit, match=word):
        run(raw, tmp_path / "o", "--demo-score", "amount", "--days", days)
    assert not (tmp_path / "o").exists()
