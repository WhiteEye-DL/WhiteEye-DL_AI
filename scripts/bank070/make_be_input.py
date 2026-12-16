"""BE 070 빌드 입력 만들기 — 원본 CSV에서 070 은행이 보낸 · 받은 거래만 골라 BE `prepare_model_sample`이 읽는 폴더를 만든다.

모델 점수가 아직 없을 때(화면 · 빌드 연결 시험용, 모델 결과 아님)
  python scripts/bank070/make_be_input.py --raw <HI-Small_Trans.csv> --out outputs/be_input_070_demo --demo-score amount

모델 점수가 있을 때(scores.parquet = 화면에 쓸 날의 해당 은행 거래 전부에 대한 tx_id · score. 그 앞날 점수가 섞여 있으면 빼고 쓴다)
  python scripts/bank070/make_be_input.py --raw <HI-Small_Trans.csv> --out outputs/be_input_070_gnn \
      --scores scores.parquet --model-run-id gnn070-s42 --model-name "GNN 070"

다른 은행 · 다른 날(예: 001 은행 9/9 하루)
  python scripts/bank070/make_be_input.py --raw <HI-Small_Trans.csv> --out outputs/be_input_001_0909 \
      --bank 001 --days 2022-09-09 --scores scores_001_0909.parquet --model-run-id <이름> --model-name "<화면 이름>"

만드는 파일
  transactions.parquet : 9/1부터 --days 마지막 날까지 거래(기본 9/1~9/8). 은행은 원본 문자열(from_bank · to_bank = "070")과 정수(from_bank_id · to_bank_id) 둘 다.
  scores.parquet       : --days 날만(기본 9/7 · 9/8). rank_in_day = 그 은행 안에서 날짜별 1..N(점수 높은 순, 같으면 tx_id 작은 순 — 평가 코드와 같음)
  rule_hits.parquet    : 열 이름만 있는 빈 파일(그 은행 거래로 다시 계산한 규칙이 아직 없음)
  model_card.json      : 모델 이름 · 데이터 버전 · 안내 문구

임시 검증용이다. --days 마지막 날 뒤 거래와 정답(라벨 · 패턴) 열은 넣지 않는다. 결과 폴더는 커밋하지 않는다.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import tempfile
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.bank_view import check_bank_id, check_scores  # noqa: E402
from whiteeye.data.bank070 import DAY0, LAST_DAY, fit_fx_all_banks, load_bank_raw  # noqa: E402
from whiteeye.features.fx import add_usd_amounts  # noqa: E402
from whiteeye.service.schema import FORBIDDEN, SCHEMAS, rank_in_day  # noqa: E402

SCORE_DAYS = (6, 7)                                   # 기본 9/7 · 9/8 (--days로 바꿈)
MAX_DAY = 17                                          # 9/18. 원본 HI-Small의 마지막 온전한 날
DEMO_NOTE = "시연 연결용 임시 점수 — 모델 결과 아님"
TMP_NOTE = "임시 검증용 데이터(wk1212) — 공식 결과 아님"
MODEL_RUN_ID = re.compile(r"[A-Za-z0-9_.-]+")          # BE prepare_model_sample 이 받는 이름
TX_COLS = ["tx_id", "event_time", "day", "from_bank", "from_bank_id", "from_account", "to_bank", "to_bank_id", "to_account",
           "amount_paid", "payment_currency", "amount_received", "receiving_currency", "amount_usd_est", "payment_format"]


def parse_days(text: str) -> tuple[int, ...]:
    """'2022-09-09' 또는 '2022-09-07,2022-09-08' → DAY0 기준 날 번호(오름차순)."""
    days = []
    for part in (x.strip() for x in text.split(",") if x.strip()):
        try:
            d = (dt.datetime.strptime(part, "%Y-%m-%d") - DAY0).days
        except ValueError:
            raise ValueError(f"--days는 2022-09-09처럼 적어 주세요(여러 날은 쉼표로): {part}") from None
        if not 1 <= d <= MAX_DAY:
            raise ValueError(f"--days는 2022-09-02 ~ {_day_text(MAX_DAY)} 사이여야 합니다(9/1은 이력용): {part}")
        days.append(d)
    if not days or len(set(days)) != len(days):
        raise ValueError(f"--days에 날짜가 없거나 겹칩니다: {text}")
    return tuple(sorted(days))


def _days_label(days: tuple[int, ...]) -> str:
    return " · ".join(f"9/{d + 1}" for d in days)


def make_transactions(raw_csv: Path, bank: str, score_days: tuple[int, ...] = SCORE_DAYS) -> pl.DataFrame:
    """bank 이 보낸 · 받은 9/1 ~ score_days 마지막 날 거래. 정답 열은 뺀다."""
    tx = load_bank_raw(raw_csv, bank, last_day=max(score_days))
    if tx.is_empty():
        raise ValueError(f'은행 "{bank}" 거래가 한 건도 없습니다. 은행 번호는 원본 그대로 앞자리 0까지 적어 주세요(예: 070).')
    empty = [d for d in score_days if tx.filter(pl.col("day") == d).is_empty()]
    if empty:
        raise ValueError(f"{' · '.join(f'9/{d + 1}' for d in empty)} 거래가 없습니다. 원본 파일이 끝까지 받아졌는지 확인해 주세요.")
    tx = add_usd_amounts(tx.lazy(), fit_fx_all_banks(raw_csv)).collect().sort("tx_id")
    tx = tx.with_columns(
        pl.col("tx_id").cast(pl.Int64),
        pl.col("timestamp").dt.strftime("%Y-%m-%dT%H:%M:00").alias("event_time"),
        pl.col("timestamp").dt.strftime("%Y-%m-%d").alias("day"),
        pl.col("from_bank").cast(pl.Int64).alias("from_bank_id"),
        pl.col("to_bank").cast(pl.Int64).alias("to_bank_id"),
        pl.col("amount_paid_usd").cast(pl.Float64).alias("amount_usd_est"),
    ).select(TX_COLS)
    nulls = [c for c in TX_COLS if tx[c].null_count()]
    if nulls:
        why = " 9/2~9/5 거래에서 환율을 구하지 못한 통화가 있습니다." if nulls == ["amount_usd_est"] else ""
        raise ValueError(f"거래에 빈 값이 있습니다: {', '.join(nulls)}.{why}")
    return tx


def _day_text(d: int) -> str:
    return (DAY0 + dt.timedelta(days=d)).strftime("%Y-%m-%d")


def make_scores(tx: pl.DataFrame, scores: pl.DataFrame | None, model_run_id: str, bank: str,
                score_days: tuple[int, ...] = SCORE_DAYS) -> pl.DataFrame:
    """scores=None 이면 금액(USD 환산) 순 임시 점수. 순위는 bank 안에서 날짜별 1..N."""
    cand = tx.filter(pl.col("day").is_in([_day_text(d) for d in score_days]))
    if scores is None:
        s = cand.select("tx_id", "day", pl.col("amount_usd_est").alias("score_raw"))
    else:
        if "tx_id" in scores.columns and scores["tx_id"].dtype.is_integer():
            early = set(tx["tx_id"].to_list()) - set(cand["tx_id"].to_list())      # 화면에 쓸 날 앞의 거래(모델 선택용 점수)는 쓰지 않음
            n = scores.height
            scores = scores.filter(~pl.col("tx_id").cast(pl.Int64).is_in(list(early)))
            if n > scores.height:
                print(f"참고: 점수 파일에 있던 {_days_label(score_days)} 앞의 {bank} 거래 점수 {n - scores.height:,}건은 빼고 씁니다.")
        issues = check_scores(cand["tx_id"], scores)
        if issues:
            msg = ["점수 파일을 쓸 수 없습니다."] + [f"  - {i}" for i in issues]
            if any(i.startswith("후보") for i in issues):
                msg += [f'  점수는 {_days_label(score_days)}에 "{bank}" 은행이 보낸 · 받은 거래 {cand.height:,}건에 정확히 하나씩 있어야 합니다.',
                        f"  (후보 밖 점수 = 다른 은행끼리의 거래이거나 {_days_label(score_days)} 밖 거래)"]
            raise ValueError("\n".join(msg))
        s = cand.select("tx_id", "day").join(
            scores.select(pl.col("tx_id").cast(pl.Int64), pl.col("score").cast(pl.Float64).alias("score_raw")), on="tx_id", how="left")
    s = s.sort("tx_id")
    return s.with_columns(rank_in_day(s).alias("rank_in_day"), pl.lit(model_run_id).alias("model_run_id")).select(
        "tx_id", "day", "score_raw", "rank_in_day", "model_run_id")


def make_card(model_run_id: str, model_name: str, bank: str, scenario: str, demo: bool, note: str = "") -> dict:
    return {
        "model_run_id": model_run_id, "model": model_name,
        "train_period": None if demo else "2022-09-02~2022-09-05",
        "data_version": f"HI-Small-{bank}{scenario}-wk1212",
        "val_metrics": {},
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "note": " / ".join(x for x in (DEMO_NOTE if demo else "", TMP_NOTE, note) if x),
        "view_bank": bank, "scenario": scenario,
        "status": "reference" if scenario == "C-ref" else "preliminary",
    }


def make_be_input(raw_csv: Path, out: Path, bank: str = "070", scores_path: Path | None = None, model_run_id: str | None = None,
                  model_name: str | None = None, scenario: str = "A", note: str = "",
                  score_days: tuple[int, ...] = SCORE_DAYS) -> dict:
    """source 폴더를 만들고 요약을 돌려준다. 중간에 실패하면 out 은 생기지 않는다."""
    raw_csv, out = Path(raw_csv), Path(out)
    bank = check_bank_id(bank)
    demo = scores_path is None
    if demo:
        model_run_id, model_name = model_run_id or f"demo-amount-{bank}", model_name or "금액 순 정렬(임시 점수)"
    if not model_run_id or not model_name:
        raise ValueError("--scores를 쓸 때는 --model-run-id와 --model-name도 적어 주세요.")
    if not MODEL_RUN_ID.fullmatch(model_run_id):
        raise ValueError(f"--model-run-id에는 영문 · 숫자 · _ . - 만 쓸 수 있습니다: {model_run_id}")
    if out.exists():
        raise ValueError(f"이미 있는 폴더입니다. 덮어쓰지 않으니 새 이름을 지정해 주세요: {out}")
    for p, what in ((raw_csv, "원본 CSV"), (scores_path, "점수 파일")):
        if p is not None and not Path(p).is_file():
            raise ValueError(f"{what}를 찾을 수 없습니다: {p}")
    scores = None
    if not demo:
        try:
            scores = pl.read_parquet(scores_path)
        except Exception as e:
            raise ValueError(f"점수 파일을 읽을 수 없습니다. tx_id · score 열이 있는 parquet 파일인지 확인해 주세요: {scores_path}") from e

    tx = make_transactions(raw_csv, bank, score_days)
    sc = make_scores(tx, scores, model_run_id, bank, score_days)
    files = {"transactions": tx, "scores": sc, "rule_hits": pl.DataFrame(schema=SCHEMAS["rule_hits"])}
    _self_check(files, bank, max(score_days))

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as t:
        stage = Path(t) / "source"
        stage.mkdir()
        for name, df in files.items():
            df.write_parquet(stage / f"{name}.parquet")
        card = make_card(model_run_id, model_name, bank, scenario, demo, note)
        (stage / "model_card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(out)
    return {"거래": tx.height, "기간": f"{tx['day'].min()} ~ {tx['day'].max()}",
            "점수": {d: n for d, n in sc.group_by("day").len().sort("day").iter_rows()}, "모델": model_run_id, "안내 문구": card["note"]}


def _self_check(files: dict[str, pl.DataFrame], bank: str, last_day: int = LAST_DAY) -> None:
    """쓰기 직전 확인. 걸리면 파일을 만들지 않는다."""
    tx, sc = files["transactions"], files["scores"]
    bad = [f"{n}.{c}" for n, df in files.items() for c in df.columns if FORBIDDEN.search(c)]
    outside = tx.filter((pl.col("from_bank") != bank) & (pl.col("to_bank") != bank)).height
    per_day = sc.group_by("day").agg(pl.len().alias("n"), pl.col("rank_in_day").min().alias("lo"),
                                     pl.col("rank_in_day").max().alias("hi"), pl.col("rank_in_day").n_unique().alias("u"))
    for wrong, msg in (
        (bad, f"정답 열이 들어 있습니다: {bad}"),
        (tx.schema["from_bank"] != pl.String or tx.schema["to_bank"] != pl.String, "은행 번호가 문자열이 아닙니다(앞자리 0이 사라짐)"),
        (outside, f"{bank} 은행과 무관한 거래가 {outside}건 있습니다"),
        (tx["day"].max() > _day_text(last_day), f"{_day_text(last_day)} 뒤 거래가 들어 있습니다"),
        (per_day.filter((pl.col("lo") != 1) | (pl.col("hi") != pl.col("n")) | (pl.col("u") != pl.col("n"))).height, "날짜별 순위가 1..N이 아닙니다"),
    ):
        if wrong:
            raise ValueError(f"만든 파일이 조건에 맞지 않아 저장하지 않았습니다: {msg}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, type=Path, help="원본 HI-Small_Trans.csv 경로")
    ap.add_argument("--out", required=True, type=Path, help="새로 만들 폴더(이미 있으면 멈춤)")
    ap.add_argument("--bank", default="070", help="원본 은행 번호 그대로(앞자리 0 포함). 기본 070")
    ap.add_argument("--days", default="2022-09-07,2022-09-08",
                    help="점수 · 화면에 쓸 날(쉼표로 여러 날). 거래는 9/1부터 마지막 날까지 넣는다. 기본 2022-09-07,2022-09-08")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--scores", type=Path, help="모델 점수 parquet(tx_id, score)")
    g.add_argument("--demo-score", choices=["amount"], help="모델 점수가 없을 때 쓰는 임시 점수(amount = 금액 큰 순)")
    ap.add_argument("--model-run-id", help="모델 실행 이름(영문 · 숫자 · _ . -). --scores를 쓸 때 필수")
    ap.add_argument("--model-name", help="화면에 보일 모델 이름. --scores를 쓸 때 필수")
    ap.add_argument("--scenario", choices=["A", "B1", "C-ref"], default="A", help="점수를 만든 조건. 전체 은행으로 학습한 모델이면 C-ref")
    ap.add_argument("--note", default="", help="model_card에 덧붙일 설명")
    a = ap.parse_args(argv)
    if a.scores is None and a.demo_score is None:
        raise SystemExit("오류: 점수가 필요합니다. 모델 점수가 있으면 --scores <파일>, 아직 없으면 --demo-score amount 를 붙여 주세요.")
    try:
        info = make_be_input(a.raw, a.out, a.bank, a.scores, a.model_run_id, a.model_name, a.scenario, a.note,
                             parse_days(a.days))
    except ValueError as e:
        raise SystemExit(f"오류: {e}") from None
    print(f"완료: {a.out}")
    for k, v in info.items():
        print(f"  {k}: {v}")
    print(f"다음(BE 저장소에서): python -m whiteeye_be.prepare_model_sample --source {a.out.resolve()} --out data/inputs_{a.bank}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):             # 윈도우 터미널에서 한글이 깨지거나 멈추지 않게
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    main()
