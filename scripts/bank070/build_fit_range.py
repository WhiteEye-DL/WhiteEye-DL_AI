"""환율 · 범주 목록을 더 앞선 날만으로 적합한 은행 데이터를 만든다(build_070a.py 는 그대로 둔다).

검증일을 9/4 · 9/5 · 9/6 으로 나누는 실험(lab.py FOLDS)에서 기본값(9/2~5)으로 구한 환율에는 검증일 거래가 들어간다.
첫 검증일보다 앞선 9/2~3 만 쓰려면 --fit-days 1 2 를 준다. 나머지 인자는 build_070a.py 와 같다.

  PYTHONPATH=src python scripts/bank070/build_fit_range.py --fit-days 1 2 --bank 012 --raw <원본 폴더> --out outputs/wk1214_012A_fit0203
"""
import json
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_070a as base  # noqa: E402


def main():
    av = sys.argv
    i = av.index("--fit-days")
    days = (int(av[i + 1]), int(av[i + 2]))
    cmd = "PYTHONPATH=src python scripts/bank070/build_fit_range.py " + " ".join(av[1:])
    del av[i:i + 3]
    out = Path(av[av.index("--out") + 1])            # 기본 폴더를 덮어쓰지 않게 --out 은 꼭 받는다
    if (out / "manifest.json").exists():
        sys.exit(f"이미 있음: {out}")
    base.FIT_DAYS = days
    base.B.fit_fx_all_banks = partial(base.B.fit_fx_all_banks, fit_days=days)
    base.B.fit_vocab = partial(base.B.fit_vocab, fit_days=days)
    base.CODE = [*base.CODE, "scripts/bank070/build_fit_range.py"]      # 데이터 버전이 기본 데이터와 겹치지 않는다
    base.main()
    p = out / "manifest.json"
    m = json.loads(p.read_text("utf-8"))
    m["command"] = cmd
    p.write_text(json.dumps(m, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    main()
