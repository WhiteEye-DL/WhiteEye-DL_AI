"""IBM AMLworld 원본 CSV 로딩 및 Parquet 변환.

원본 파일(data/raw)은 절대 수정하지 않는다. 변환 결과는 data/interim 에 저장한다.
원본 헤더에는 'Account' 컬럼이 두 번 등장하므로 위치 기반으로 이름을 다시 붙인다.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

RAW_COLUMNS = [
    "Timestamp", "From Bank", "Account", "To Bank", "Account",
    "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency",
    "Payment Format", "Is Laundering",
]
CANON_COLUMNS = [
    "timestamp", "from_bank", "from_account", "to_bank", "to_account",
    "amount_received", "receiving_currency", "amount_paid", "payment_currency",
    "payment_format", "is_laundering",
]
SCHEMA = {
    "timestamp": pl.String, "from_bank": pl.String, "from_account": pl.String,
    "to_bank": pl.String, "to_account": pl.String, "amount_received": pl.Float64,
    "receiving_currency": pl.String, "amount_paid": pl.Float64,
    "payment_currency": pl.String, "payment_format": pl.String, "is_laundering": pl.Int8,
}
TS_FORMAT = "%Y/%m/%d %H:%M"


def check_header(csv_path: Path) -> list[str]:
    with open(csv_path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    if header != RAW_COLUMNS:
        raise ValueError(f"예상과 다른 헤더: {header}")
    return header


def scan_trans(csv_path: Path) -> pl.LazyFrame:
    """원본 거래 CSV 를 표준 컬럼명으로 지연 로딩. tx_id = 원본 파일의 데이터 행 순번(0부터)."""
    check_header(csv_path)
    # schema= 를 new_columns 와 같이 주면 polars 1.35(Colab 기본)에서 조용히 무시돼 은행 ID 가 정수로 읽힌다(앞자리 0 사라짐).
    # 모두 문자열로 읽고 SCHEMA 대로 바꾼다.
    lf = pl.scan_csv(csv_path, has_header=False, skip_rows=1, new_columns=CANON_COLUMNS, infer_schema=False)
    return (
        lf.with_row_index("tx_id")
        .with_columns(
            pl.col("timestamp").str.strptime(pl.Datetime("ms"), TS_FORMAT).alias("timestamp"),
            *[pl.col(c).cast(t) for c, t in SCHEMA.items() if t != pl.String],
            # 은행 ID 는 원본이 '010' 처럼 0-padding 문자열. accounts.csv 는 '10' 형식 → 정수로 정규화
            pl.col("from_bank").cast(pl.Int64).alias("from_bank_id"),
            pl.col("to_bank").cast(pl.Int64).alias("to_bank_id"),
        )
    )


def convert_trans_to_parquet(csv_path: Path, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scan_trans(csv_path).sink_parquet(out_path, compression="zstd")
    return out_path


def load_accounts(csv_path: Path) -> pl.DataFrame:
    df = pl.read_csv(
        csv_path,
        schema={"Bank Name": pl.String, "Bank ID": pl.String, "Account Number": pl.String,
                "Entity ID": pl.String, "Entity Name": pl.String},
    )
    df = df.rename({"Bank Name": "bank_name", "Bank ID": "bank_id_raw",
                    "Account Number": "account", "Entity ID": "entity_id",
                    "Entity Name": "entity_name"})
    return df.with_columns(
        pl.col("bank_id_raw").cast(pl.Int64).alias("bank_id"),
        # 'Portugal Bank #4507' → 'Portugal' / 'Sole Proprietorship #50438' → 'Sole Proprietorship'
        pl.col("bank_name").str.replace(r"\s*Bank\s*#\d+$", "").alias("bank_country"),
        pl.col("entity_name").str.replace(r"\s*#\d+$", "").alias("entity_type"),
    )


def account_key(bank: pl.Expr, account: pl.Expr) -> pl.Expr:
    """계좌 식별 키 = 정수화한 은행ID + ':' + 계좌번호."""
    return pl.concat_str([bank.cast(pl.String), pl.lit(":"), account])
