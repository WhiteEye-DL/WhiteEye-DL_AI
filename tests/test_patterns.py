

from whiteeye.data.patterns import match_patterns, parse_patterns  # noqa: E402

TEXT = """BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 2-degree Fan-Out
2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1
2022/09/01 04:33,021174,800737690,020,80020C5B0,8630.40,Euro,8630.40,Euro,ACH,1
END LAUNDERING ATTEMPT - FAN-OUT

BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 2 hops
2022/09/02 00:03,01467,8013C4030,020,80BC62F10,5.10,Yuan,5.10,Yuan,ACH,1
END LAUNDERING ATTEMPT - CYCLE
"""


def test_parse_and_match(tmp_path):
    fp = tmp_path / "p.txt"; fp.write_text(TEXT)
    att, rows = parse_patterns(fp)
    assert att["pattern_type"].to_list() == ["FAN-OUT", "CYCLE"]
    assert att["n_rows"].to_list() == [2, 1]
    assert rows["from_bank_id"].to_list() == [21174, 21174, 1467]  # 0-padding 정규화
    trans = rows.drop(["pattern_id", "row_in_pattern"]).with_row_index("tx_id")
    m = match_patterns(rows, trans)
    assert m["tx_id"].null_count() == 0 and m["tx_id"].n_unique() == 3
