"""검증기 적대적 평가 세트 실행 — 오류 유형별 탐지율 · 올바른 문장 오차단율.

    python scripts/eval_validator.py [--cases tests/fixtures/validator_cases/cases.json] [--laws <laws.jsonl>]
                                     [--doc docs/validator_eval.md] [--no-write]

- 사례마다 오류 없는 기본 의견(base)을 만들고, 평가 문장 하나를 해당 칸 끝에 붙여 validate_opinion 을 돌린다.
- 탐지: 기대 오류 코드가 그 문장 위치(where)의 issue 로 나오면 성공(심각도 무관).
- 오차단(false block): 올바른 문장(expect=null) 위치에 severity=error 가 하나라도 나오면 오차단. 경고는 따로 센다.
- 결과 표를 docs/validator_eval.md 의 <!-- EVAL:BEGIN --> ~ <!-- EVAL:END --> 사이에 쓴다(분석 문단은 사람이 씀).
- 합성 데이터만 쓴다. LLM 호출 없음.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from whiteeye.review import CaseFacts, load_laws  # noqa: E402
from whiteeye.review.validate import validate_opinion  # noqa: E402

TYPE_NAMES = {
    "tx_amount": "(1) 거래 ID ↔ 금액 오연결",
    "computed": "(2) 계산값(합계 · 건수 · 비율 · 배수) 틀림",
    "unknown_tx": "(3) 없는 거래 ID",
    "future": "(4) 기준 시각 이후 거래 · 사건",
    "unsupported": "(5) 근거 없는 판단 · 권고",
    "role": "(6) AI 권고 ↔ 담당자 결정 혼동",
    "abstain": "(7) 정보 부족인데 확신 권고",
    "quote_changed": "A. 인용문 내용 변경(숫자 · 부정어 · 용어)",
    "quote_cut": "A. 인용문 끊김(부정어 직전 · 숫자 중간)",
    "relation": "관계(보내는 · 받는 계좌) 틀림",
    # EV 세트(set="ev"): 근거 주소가 문장을 실제로 받치는가 — docs/validator_eval.md §6
    "ev_a": "(a) 맞는 주소 · 틀린 금액",
    "ev_b": "(b) 다른 거래의 사실(금액 외 속성 포함)",
    "ev_c": "(c) 약한 근거(주장 강도 > refs)",
    "ev_d": "(d) 기준 시각 · 대상 거래 이후 근거",
    "ev_e": "(e) 인용문은 맞고 해석이 틀림",
}
BEGIN, END = "<!-- EVAL:BEGIN -->", "<!-- EVAL:END -->"
EV_BEGIN, EV_END = "<!-- EVAL-EV:BEGIN -->", "<!-- EVAL-EV:END -->"


def base_opinion(cf: CaseFacts) -> dict:
    t = cf.target
    tid = f"TX{t.tx_id}"
    return {
        "case_id": cf.case_id,
        "facts": [{"text": f"{tid}은 {t.sender} 계좌에서 {t.receiver} 계좌로 보낸 거래입니다.",
                   "refs": [f"tx:{t.tx_id}.sender", f"tx:{t.tx_id}.receiver"]}],
        "inferences": [], "criteria": [],
        "citations": [{"doc_id": "FTRA_Act-제4조-1", "article": "제4조 제1항", "purpose": "의심거래 보고 절차"}],
        "missing_info": [], "additional_checks": [],
        "ai_recommendation": "recommend_investigation",
        "generator": {"mode": "mock", "model": "none", "prompt_version": "eval", "kb_version": "excerpt"},
    }


def run(cases_path: Path, laws_path: Path | None) -> dict:
    data = json.loads(cases_path.read_text("utf-8"))
    laws = load_laws(laws_path or cases_path.parent / data["laws"])
    facts = {k: CaseFacts.from_dict(v) for k, v in data["cases"].items()}
    for k, cf in facts.items():
        r = validate_opinion(base_opinion(cf), cf, laws=laws)
        assert r.ok, (k, [i.to_dict() for i in r.issues])
    rows = []
    for it in data["items"]:
        cf = facts[it["case"]]
        sec = it["section"]
        if sec == "opinion":
            op, where = copy.deepcopy(it["item"]), "ai_recommendation"
        else:
            op = base_opinion(cf)
            if sec == "ai_recommendation":
                op[sec], where = it["item"], sec
            else:
                where = f"{sec}[{len(op[sec])}]"
                op[sec].append(it["item"])
        res = validate_opinion(op, cf, laws=laws)
        at = res.at(where)
        rows.append({**it, "where": where, "codes": [i.code for i in at],
                     "errors": [i.code for i in at if i.severity == "error"],
                     "warnings": [i.code for i in at if i.severity != "error"],
                     "issues": [i.to_dict() for i in at]})
    return {"rows": rows}


def _expects(r: dict) -> list[str]:
    """기대 코드(문자열 하나 또는 '이 중 하나' 목록)."""
    e = r["expect"]
    return list(e) if isinstance(e, list) else [e]


def summarize(rows: list[dict], set_name: str = "base") -> dict:
    """set_name: 문항의 set 값("base" = 기존 111문장, "ev" = 근거 지지 held-out 세트)."""
    rows = [r for r in rows if r.get("set", "base") == set_name]
    by = defaultdict(lambda: {"n": 0, "hit": 0, "blocked": 0, "miss": []})
    ok_rows = [r for r in rows if r["expect"] is None]
    for r in rows:
        if r["expect"] is None:
            continue
        b = by[r["type"]]
        b["n"] += 1
        b["blocked"] += bool(r["errors"])
        if set(_expects(r)) & set(r["codes"]):
            b["hit"] += 1
        else:
            b["miss"].append(r)
    fb = [r for r in ok_rows if r["errors"]]
    warn = [r for r in ok_rows if not r["errors"] and r["warnings"]]
    return {"by": dict(by), "n_ok": len(ok_rows), "false_block": fb, "warn_only": warn,
            "wrong_rows": [r for r in rows if r["expect"] is not None]}


def render(s: dict, begin: str = BEGIN, end: str = END, detail: bool = False) -> str:
    L = [begin, "", "| 오류 유형 | 문장 수 | 기대 코드 탐지 | 탐지율 | error 로 차단(코드 무관) |", "|---|---:|---:|---:|---:|"]
    tot_n = tot_h = tot_b = 0
    for k in TYPE_NAMES:
        if k not in s["by"]:
            continue
        b = s["by"][k]
        tot_n, tot_h, tot_b = tot_n + b["n"], tot_h + b["hit"], tot_b + b["blocked"]
        L.append(f"| {TYPE_NAMES[k]} | {b['n']} | {b['hit']} | {b['hit'] / b['n']:.0%} | {b['blocked']} |")
    L.append(f"| **틀린 문장 전체** | **{tot_n}** | **{tot_h}** | **{tot_h / tot_n:.0%}** | **{tot_b}** |")
    n_fb = len(s["false_block"])
    L += ["", "| 올바른 문장 | 문장 수 | 오차단(error) | 오차단율 | 경고만 |", "|---|---:|---:|---:|---:|",
          f"| 전체 | {s['n_ok']} | {n_fb} | {n_fb / s['n_ok']:.0%} | {len(s['warn_only'])} |", ""]
    misses = [r for b in s["by"].values() for r in b["miss"]]
    L.append("**놓친 문장 (기대 코드가 안 나옴)**")
    L.append("")
    L += [f"- `{r['id']}` 기대 `{r['expect']}` → 나온 코드 {r['codes'] or '없음'} — {_item_text(r)}" for r in misses] or ["- 없음"]
    L += ["", "**오차단된 올바른 문장**", ""]
    L += [f"- `{r['id']}` {r['errors']} — {_item_text(r)}" for r in s["false_block"]] or ["- 없음"]
    L += ["", "**경고만 나온 올바른 문장(차단 아님)**", ""]
    L += [f"- `{r['id']}` {r['warnings']} — {_item_text(r)}" for r in s["warn_only"]] or ["- 없음"]
    if detail:
        L += ["", "**틀린 문장별 결과 (기대 → 나온 코드)**", ""]
        for r in s["wrong_rows"]:
            st = "탐지" if set(_expects(r)) & set(r["codes"]) else ("차단(다른 코드)" if r["errors"] else "통과(놓침)")
            L.append(f"- `{r['id']}` {st} · 기대 {_expects(r)} → {r['codes'] or '없음'} — {_item_text(r)}")
    L += ["", end]
    return "\n".join(L)


def _item_text(r: dict) -> str:
    it = r["item"]
    if isinstance(it, str):
        t = it
    elif r["section"] == "citations":
        t = f"{it.get('doc_id')} 「{it.get('quote', '')}」" + (f" (purpose: {it['purpose']})" if it.get("purpose") else "")
    elif r["section"] == "opinion":
        t = f"의견 전체(ai_recommendation={it.get('ai_recommendation')})"
    else:
        t = it.get("text", "")
    return t.replace("\n", " ").replace("|", "/")


def write_doc(doc: Path, table: str, begin: str = BEGIN, end: str = END) -> None:
    if doc.exists():
        s = doc.read_text("utf-8")
        if begin in s and end in s:
            s = s[:s.index(begin)] + table + s[s.index(end) + len(end):]
        else:
            s = s.rstrip() + "\n\n" + table + "\n"
    else:
        s = "# 검증기 적대적 평가 결과\n\n" + table + "\n"
    doc.write_text(s, "utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=ROOT / "tests/fixtures/validator_cases/cases.json")
    ap.add_argument("--laws", type=Path, default=None, help="laws.jsonl (기본: 평가 세트의 laws_excerpt.jsonl)")
    ap.add_argument("--doc", type=Path, default=ROOT / "docs/validator_eval.md")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--json", type=Path, default=None, help="문장별 결과 JSON 저장 경로")
    a = ap.parse_args(argv)
    out = run(a.cases, a.laws)
    s = summarize(out["rows"])
    table = render(s)
    print(table)
    ev_table = None
    if any(r.get("set") == "ev" for r in out["rows"]):
        ev_table = render(summarize(out["rows"], "ev"), EV_BEGIN, EV_END, detail=True)
        print("\n" + ev_table)
    if a.json:
        a.json.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    if not a.no_write:
        write_doc(a.doc, table)
        if ev_table:
            write_doc(a.doc, ev_table, EV_BEGIN, EV_END)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
