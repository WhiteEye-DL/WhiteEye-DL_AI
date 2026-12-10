"""IBM AMLworld *_Patterns.txt 파서 및 거래 데이터 매칭.

파일 구조(실제 확인):
    BEGIN LAUNDERING ATTEMPT - <TYPE>[:  <detail>]
    <거래 CSV 행 — Trans.csv 와 동일한 11개 컬럼, 헤더 없음>
    ...
    END LAUNDERING ATTEMPT - <TYPE>
    (빈 줄)

Patterns 파일에는 거래 ID 가 없으므로 (시각, 송신은행, 송신계좌, 수신은행, 수신계좌,
수취금액, 수취통화, 지급금액, 지급통화, 지급방식) 전체 컬럼 일치로 매칭한다.
"""
from __future__ import annotations

import re
from pathlib import Path

import polars as pl

from .io import CANON_COLUMNS, TS_FORMAT

BEGIN_RE = re.compile(r"^BEGIN LAUNDERING ATTEMPT - ([A-Z\-]+)(?::\s*(.*))?$")
END_RE = re.compile(r"^END LAUNDERING ATTEMPT - ([A-Z\-]+)")
MATCH_KEYS = [
    "timestamp", "from_bank_id", "from_account", "to_bank_id", "to_account",
    "amount_received", "receiving_currency", "amount_paid", "payment_currency",
    "payment_format",
]


def parse_patterns(fp: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(attempts, rows) 반환.

    attempts: pattern_id, pattern_type, pattern_detail, n_rows
    rows    : pattern_id, row_in_pattern, 표준 거래 컬럼들
    """
    attempts, rows = [], []
    pid, ptype, detail, k = -1, None, None, 0
    with open(fp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = BEGIN_RE.match(line)
            if m:
                pid += 1
                ptype, detail, k = m.group(1), (m.group(2) or "").strip(), 0
                attempts.append({"pattern_id": pid, "pattern_type": ptype, "pattern_detail": detail})
                continue
            if END_RE.match(line):
                ptype = None
                continue
            if ptype is None:
                raise ValueError(f"패턴 블록 밖의 행: {line[:80]}")
            vals = line.split(",")
            if len(vals) != 11:
                raise ValueError(f"컬럼 수 불일치({len(vals)}): {line[:80]}")
            rec = dict(zip(CANON_COLUMNS, vals))
            rec["pattern_id"], rec["row_in_pattern"] = pid, k
            k += 1
            rows.append(rec)
    att = pl.DataFrame(attempts)
    rws = pl.DataFrame(rows).with_columns(
        pl.col("timestamp").str.strptime(pl.Datetime("ms"), TS_FORMAT),
        pl.col("from_bank").cast(pl.Int64).alias("from_bank_id"),
        pl.col("to_bank").cast(pl.Int64).alias("to_bank_id"),
        pl.col("amount_received").cast(pl.Float64),
        pl.col("amount_paid").cast(pl.Float64),
        pl.col("is_laundering").cast(pl.Int8),
    )
    att = att.join(rws.group_by("pattern_id").agg(pl.len().alias("n_rows")), on="pattern_id", how="left")
    return att, rws


def match_patterns(rows: pl.DataFrame, trans: pl.LazyFrame | pl.DataFrame) -> pl.DataFrame:
    """패턴 행마다 일치하는 tx_id 목록을 찾는다. 반환: pattern_id,row_in_pattern,tx_id(null=미매칭)."""
    t = trans.lazy() if isinstance(trans, pl.DataFrame) else trans
    # 후보 축소: 패턴에 등장한 송신 계좌만
    accts = rows.select("from_account").unique()
    cand = (
        t.join(accts.lazy(), on="from_account", how="semi")
        .select(["tx_id", "is_laundering", *MATCH_KEYS])
        .collect()
    )
    return rows.select(["pattern_id", "row_in_pattern", *MATCH_KEYS]).join(
        cand, on=MATCH_KEYS, how="left"
    )
