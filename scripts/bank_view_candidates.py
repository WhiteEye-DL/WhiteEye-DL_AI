"""은행 시야(관측 범위 A) 평가 후보를 원본 CSV 에서 만들고 기록값과 대조한다 (spec v0.6 DATA §9).

사용
  python scripts/bank_view_candidates.py <HI-Small_Trans.csv> --bank 070 [--bank 012] [--out outputs/bank_view]
결과
  표준 출력: 구간별 거래 · 양성 수, 기록값 대조, 정수 ID 로 걸렀을 때 섞이는 다른 은행 문자열
  --out 을 주면 <out>/<bank>/candidates.parquet(tx_id · day · direction, 라벨 없음) 과 counts.json
  (라벨 · 원본 데이터는 저장소에 올리지 않는다. outputs/ 는 git 에 넣지 않음)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from whiteeye import bank_view as bv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--bank", action="append", required=True, help="원본 은행 문자열(예 070)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raw = bv.read_raw_bank_columns(a.csv)
    ok = True
    for bank in a.bank:
        cand = bv.bank_candidates(raw, bank)
        counts = bv.candidate_counts(cand)
        issues = bv.check_candidate_counts(cand, bv.RECORDED_POSITIVES.get(bank, {}))
        merge = bv.integer_merge_effect(raw, bank)
        dirs = cand.filter(cand["is_laundering"] == 1).group_by("direction").len().sort("direction").rows()
        print(f"[{bank}] 구간별 {json.dumps(counts, ensure_ascii=False)}")
        print(f"[{bank}] 양성 방향(0 내부 · 1 송금 · 2 수취, 10일 전체): {dirs}")
        print(f"[{bank}] 정수 ID 로 걸렀을 때 더 들어오는 거래 {merge['extra_rows']}건 · 양성 {merge['extra_pos']}건 · "
              f"원본 문자열 {merge['merged_strings']}")
        print(f"[{bank}] 기록값 대조: {'일치' if not issues else issues}")
        ok &= not issues or bank not in bv.RECORDED_POSITIVES
        if a.out:
            d = Path(a.out) / bank
            d.mkdir(parents=True, exist_ok=True)
            cand.select("tx_id", "day", "direction").write_parquet(d / "candidates.parquet")
            (d / "counts.json").write_text(json.dumps({"bank_id": bank, "counts": counts, "integer_merge": merge,
                                                       "check_issues": issues}, ensure_ascii=False, indent=2), "utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
