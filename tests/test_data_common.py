import polars as pl

from whiteeye.data.groups import build_group_tables
from whiteeye.features.build import static_features
from whiteeye.features.leakage import check_feature_names


def test_group_tables_first_seen_and_size():
    base = pl.DataFrame({"tx_id": [0, 1, 2, 3, 4, 5], "t": [10, 20, 3000, 3100, 9000, 9100],
                         "day": [0, 0, 2, 2, 6, 6], "split": ["train", "train", "train", "train", "val", "val"]})
    pt = pl.DataFrame({"pattern_id": [0, 0, 1, 1], "pattern_type": ["CYCLE", "CYCLE", "FAN-IN", "FAN-IN"],
                       "tx_id": [1, 4, 5, None]})
    g, txg = build_group_tables(base.with_columns(pl.col("tx_id").cast(pl.UInt32)),
                                pt.with_columns(pl.col("tx_id").cast(pl.UInt32)))
    d = {r["group_id"]: r for r in g.to_dicts()}
    assert d[0]["first_seen_group"] is False and d[0]["n_train"] == 1 and d[0]["n_val"] == 1
    assert d[1]["first_seen_group"] is True and d[1]["first_split"] == "val"
    assert txg["tx_id"].to_list() == [1, 4, 5]
    # 그룹 정보 컬럼은 특성 이름 검사에서 걸려야 함
    assert set(check_feature_names(txg.columns)) == {"group_id", "pattern_type", "group_size", "first_seen_group"}


def test_entity_vocab_fixed_across_datasets():
    hi = ["Corporation", "Country", "Direct", "Individual", "Partnership", "Sole Proprietorship"]
    nodes_li = pl.DataFrame({"node": [0, 1], "bank_id": [1, 1], "entity_type": ["Individual", "Partnership"]})
    base = pl.DataFrame({"tx_id": [0], "src": [0], "dst": [1], "from_bank_id": [1], "to_bank_id": [1]})
    f_default = static_features(base, nodes_li, None)
    f_fixed = static_features(base, nodes_li, None, entity_vocab=hi)
    assert f_default["src_entity_type"].to_list() == [0]          # 데이터셋 자체 사전 → 코드 밀림
    assert f_fixed["src_entity_type"].to_list() == [3] and f_fixed["dst_entity_type"].to_list() == [4]
