"""검증기 독립 평가(EV2) — 규칙을 모르는 작성자가 만든 새 사례 · 문장으로 차단 여부만 본다.

    python scripts/eval_validator_ev2.py [--src <검증기 src 경로>] [--label after] [--json out.json]

- 세트: tests/fixtures/validator_cases_ev2/cases_ev2.json (커밋 6c2f641 로 고정, 실행 전 라벨 의심 문항 등록).
- 사례마다 오류 없는 기본 의견을 만들고 평가 문장 하나를 해당 칸 끝에 붙여 validate_opinion 을 돌린다.
- 기대 코드가 없는 세트라 판정은 「그 위치에 severity=error 가 나왔는가(차단)」 하나다.
  틀린 문장(is_error) 차단 = 탐지(TP), 올바른 문장 차단 = 오차단(FP). 경고만 나온 경우는 따로 센다.
- --src 로 수정 전 검증기(def7e49) 를 지정해 같은 세트로 비교한다. LLM 호출 없음.
"""
from __future__ import annotations

import argparse, copy, json, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "tests/fixtures/validator_cases_ev2/cases_ev2.json"
TYPES = {"ev_a": "(a) 맞는 주소 · 틀린 금액", "ev_b": "(b) 다른 거래의 사실", "ev_c": "(c) 약한 근거(과장)",
         "ev_d": "(d) 기준 시각 · 대상 거래 이후 근거", "ev_e": "(e) 인용문은 맞고 해석이 틀림"}


def base_opinion(cf) -> dict:
    t = cf.target
    return {"case_id": cf.case_id,
            "facts": [{"text": f"TX{t.tx_id}은 {t.sender} 계좌에서 {t.receiver} 계좌로 보낸 거래입니다.",
                       "refs": [f"tx:{t.tx_id}.sender", f"tx:{t.tx_id}.receiver"]}],
            "inferences": [], "criteria": [],
            "citations": [{"doc_id": "FTRA_Act-제4조-1", "article": "제4조 제1항", "purpose": "의심거래 보고 절차"}],
            "missing_info": [], "additional_checks": [], "ai_recommendation": "recommend_investigation",
            "generator": {"mode": "mock", "model": "none", "prompt_version": "eval", "kb_version": "excerpt"}}


def run(src: Path, cases: Path) -> dict:
    sys.path.insert(0, str(src))
    from whiteeye.review import CaseFacts, load_laws
    from whiteeye.review.validate import validate_opinion
    data = json.loads(cases.read_text("utf-8"))
    laws = load_laws(cases.parent / data["laws"])
    facts = {k: CaseFacts.from_dict(v) for k, v in data["cases"].items()}
    base_err = {k: [i.to_dict() for i in validate_opinion(base_opinion(cf), cf, laws=laws).issues
                    if i.severity == "error"] for k, cf in facts.items()}
    rows, t0 = [], time.perf_counter()
    for it in data["items"]:
        cf, sec = facts[it["case"]], it["section"]
        op = base_opinion(cf)
        where = f"{sec}[{len(op[sec])}]"
        op[sec].append(copy.deepcopy(it["item"]))
        res = validate_opinion(op, cf, laws=laws)
        at = res.at(where)
        rows.append({"id": it["id"], "case": it["case"], "section": sec, "type": it["type"], "is_error": it["is_error"],
                     "errors": [i.code for i in at if i.severity == "error"],
                     "warnings": [i.code for i in at if i.severity != "error"],
                     "elsewhere_errors": sorted({i.code for i in res.issues if i.severity == "error" and i.where != where})})
    ms = (time.perf_counter() - t0) * 1000 / len(rows)
    return {"rows": rows, "base_errors": base_err, "ms_per_item": ms, "doubtful": data.get("doubtful", [])}


def summarize(out: dict, exclude: set[str] = frozenset()) -> dict:
    rows = [r for r in out["rows"] if r["id"] not in exclude]
    by = defaultdict(lambda: [0, 0, 0])  # n, blocked, warn-only
    for r in rows:
        b = by[r["type"]]; b[0] += 1; b[1] += bool(r["errors"]); b[2] += (not r["errors"] and bool(r["warnings"]))
    bad = [r for r in rows if r["is_error"]]; ok = [r for r in rows if not r["is_error"]]
    tp = sum(bool(r["errors"]) for r in bad); fp = sum(bool(r["errors"]) for r in ok)
    rec = tp / len(bad) if bad else 0; prec = tp / (tp + fp) if tp + fp else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    return {"n_bad": len(bad), "n_ok": len(ok), "tp": tp, "fp": fp, "recall": rec, "precision": prec, "f1": f1,
            "fpr": fp / len(ok) if ok else 0, "by_type": {k: by[k] for k in list(TYPES) + ["ok"] if k in by},
            "by_section": {s: [sum(1 for r in bad if r["section"] == s), sum(bool(r["errors"]) for r in bad if r["section"] == s)]
                           for s in sorted({r["section"] for r in bad})}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "src")
    ap.add_argument("--cases", type=Path, default=CASES)
    ap.add_argument("--label", default="after")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    out = run(a.src, a.cases)
    out["label"] = a.label
    out["summary_all"] = summarize(out)
    out["summary_wo_doubtful"] = summarize(out, set(out["doubtful"]))
    s = out["summary_all"]
    print(f"[{a.label}] 탐지 {s['tp']}/{s['n_bad']} ({s['recall']:.0%}) · 오차단 {s['fp']}/{s['n_ok']} ({s['fpr']:.0%}) · "
          f"precision {s['precision']:.2f} · F1 {s['f1']:.2f} · {out['ms_per_item']:.1f} ms/문장 · 기본 의견 error {out['base_errors']}")
    for k, v in s["by_type"].items():
        print(f"   {k:5s} n={v[0]:2d} 차단 {v[1]:2d} 경고만 {v[2]:2d}")
    if a.json:
        a.json.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
