"""원본 CSV 읽기 — 은행 ID 는 원본 문자열(앞자리 0 유지). polars 버전과 무관해야 한다."""
import polars as pl

from whiteeye.data.io import RAW_COLUMNS, SCHEMA, scan_trans

ROWS = ["2022/09/01 00:20,070,8000EBD30,0012,8000F4580,3697.34,US Dollar,3697.34,US Dollar,Cheque,1",
        "2022/09/01 00:21,012,80012,070,80070,10,Euro,11.5,US Dollar,ACH,0"]


def _csv(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("\n".join([",".join(RAW_COLUMNS), *ROWS]) + "\n", "utf-8")
    return p


def test_bank_id_keeps_leading_zero(tmp_path):
    df = scan_trans(_csv(tmp_path)).collect()
    assert df["from_bank"].to_list() == ["070", "012"] and df["to_bank"].to_list() == ["0012", "070"]
    assert df["from_bank_id"].to_list() == [70, 12] and df["to_account"].to_list() == ["8000F4580", "80070"]


def test_schema_types_are_applied(tmp_path):
    df = scan_trans(_csv(tmp_path)).collect()
    for c, t in SCHEMA.items():
        if c != "timestamp":
            assert df.schema[c] == t, c
    assert df["amount_paid"].to_list() == [3697.34, 11.5] and df["is_laundering"].to_list() == [1, 0]


def test_string_bank_filter_is_pushed_down_without_error(tmp_path):
    assert scan_trans(_csv(tmp_path)).filter(pl.col("from_bank") == "070").collect().height == 1
