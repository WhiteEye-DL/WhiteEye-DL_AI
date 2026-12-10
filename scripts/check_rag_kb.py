"""RAG 지식베이스(laws.jsonl) · 평가 질문(test_questions.jsonl) 점검 (읽기 전용).

    python scripts/check_rag_kb.py --laws <laws.jsonl> --questions <test_questions.jsonl> \
        [--law-text-dir <법령 원문 txt 폴더>] [--out <결과 JSON>]

확인 항목
1. 법령 조각: 개수, 필수 칸, 조각 ID 중복 · 형식, ID 의 조 = article 칸, 법령코드 = law 칸, part ≤ parts
2. 평가 질문: Q01~Q30 · N01~N04, 필수 칸, Q 는 gold 1개 이상 · N 은 gold · evidence 빈칸
3. gold 조각 ID 가 laws.jsonl 에 있는가, evidence 키가 gold 안에 있는가
4. evidence 문구가 그 조각 원문(text)의 연속 구간인가(공백 차이만 허용)
5. (원문 폴더를 주면) 조각 본문 각 줄 · evidence 문구가 법제처 원문 txt 에 있는가(개정 표시 <…> · […] 제외)
6. 검증기 호환: gold 조각 · evidence 로 만든 인용이 validate.check_citations 를 오류 없이 통과하는가

검색 · 생성은 하지 않는다(이재혁 담당).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from whiteeye.review.kb_laws import CHUNK_ID_RE, LAW_CODES, kb_version, load_laws, squash  # noqa: E402
from whiteeye.review.kb_registry import DEFAULT_REGISTRY  # noqa: E402
from whiteeye.review.validate import Result, check_citations  # noqa: E402

LAW_TEXT_FILES = {"FTRA_Act": "FTRA_Act", "FTRA_Enf": "FTRA_Enforcement_Decree",
                  "FTRA_Rep": "FTRA_Reporting_Supervision_Regulation", "AML_CFT": "AML_CFT_Business_Regulation"}
Q_IDS = [f"Q{i:02d}" for i in range(1, 31)]
N_IDS = [f"N{i:02d}" for i in range(1, 5)]
ANNOT = re.compile(r"<[^<>]*>|\[[^\[\]]*(?:개정|신설|삭제|전문개정|본조|제목|종전)[^\[\]]*\]")


def strip_annot(s: str) -> str:
    return squash(ANNOT.sub("", s))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--laws", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--law-text-dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    errs: list[str] = []
    warn: list[str] = []
    rep: dict = {"laws_path": a.laws, "questions_path": a.questions, "kb_version": kb_version(a.laws)}

    laws = load_laws(a.laws)  # 필수 칸 · ID 중복이면 여기서 예외
    rep["n_chunks"] = len(laws)
    rep["by_law"] = dict(Counter(c.law for c in laws.values()))
    for cid, c in laws.items():
        m = CHUNK_ID_RE.match(cid)
        if not m:
            errs.append(f"조각 ID 형식: {cid}")
            continue
        code, art, part = m.groups()
        if art != c.article:
            errs.append(f"{cid}: ID 의 조 {art} != article {c.article}")
        if LAW_CODES[code] != c.law:
            errs.append(f"{cid}: 법령코드 {code} 와 law {c.law!r} 불일치")
        if int(part) != c.part or not 1 <= c.part <= c.parts:
            errs.append(f"{cid}: part {c.part}/{c.parts}")
    # 같은 조의 조각 번호가 1..parts 로 빠짐없이 있는가
    arts: dict[tuple[str, str], list[int]] = {}
    for c in laws.values():
        arts.setdefault((c.id.split("-")[0], c.article), []).append(c.part)
    for (code, art), parts in arts.items():
        n = laws[f"{code}-{art}-1"].parts if f"{code}-{art}-1" in laws else None
        if n is None or sorted(parts) != list(range(1, n + 1)):
            errs.append(f"{code}-{art}: 조각 번호 {sorted(parts)} (parts={n})")
    rep["n_articles"] = len(arts)

    qs = [json.loads(x) for x in Path(a.questions).read_text("utf-8").splitlines() if x.strip()]
    ids = [q.get("id") for q in qs]
    rep["n_questions"] = len(qs)
    if sorted(ids) != sorted(Q_IDS + N_IDS) or len(ids) != len(set(ids)):
        errs.append(f"질문 ID 목록이 Q01~Q30 · N01~N04 와 다름: {ids}")
    need = {"id", "type", "question", "gold", "evidence", "answer"}
    gold_rows = []
    for q in qs:
        miss = need - set(q)
        if miss:
            errs.append(f"{q.get('id')}: 칸 없음 {sorted(miss)}")
            continue
        qid = q["id"]
        if qid.startswith("N"):
            if q["gold"] or q["evidence"]:
                errs.append(f"{qid}: 답 없는 질문인데 gold/evidence 있음")
            continue
        if not q["gold"]:
            errs.append(f"{qid}: gold 없음")
        for g in q["gold"]:
            ok_id = g in laws
            ev = q["evidence"].get(g)
            in_chunk = bool(ok_id and ev and squash(ev) in squash(laws[g].text))
            if not ok_id:
                errs.append(f"{qid}: gold {g} 가 laws.jsonl 에 없음")
            if ev is None:
                warn.append(f"{qid}: gold {g} 의 evidence 없음")
            elif ok_id and not in_chunk:
                errs.append(f"{qid}: evidence {ev!r} 가 {g} 원문에 없음")
            gold_rows.append({"q": qid, "gold": g, "exists": ok_id, "evidence": ev, "evidence_in_chunk": in_chunk})
        extra = set(q["evidence"]) - set(q["gold"])
        if extra:
            errs.append(f"{qid}: gold 에 없는 evidence 키 {sorted(extra)}")
    rep["n_gold_refs"] = len(gold_rows)
    rep["n_gold_unique"] = len({r["gold"] for r in gold_rows})

    # 원문 대조
    if a.law_text_dir:
        src: dict[str, str] = {}
        for code, stem in LAW_TEXT_FILES.items():
            fs = sorted(Path(a.law_text_dir).glob(stem + "*.txt"))
            if len(fs) != 1:
                warn.append(f"{code}: 원문 txt {len(fs)}개")
                continue
            src[code] = strip_annot(fs[0].read_text("utf-8-sig"))
        bad_lines = []
        n_lines = 0
        for c in laws.values():
            code = c.id.split("-")[0]
            if code not in src:
                continue
            body = c.text.split("\n")
            # 첫 줄의 "<법령명> " 머리말은 지식베이스가 붙인 것이라 빼고 조 제목부터 대조
            body[0] = body[0][len(c.law):] if body[0].startswith(c.law) else body[0]
            for ln in body:
                s = strip_annot(ln)
                if len(s) < 4:
                    continue
                n_lines += 1
                if s not in src[code]:
                    bad_lines.append({"id": c.id, "line": ln[:120]})
        rep["original_check"] = {"lines": n_lines, "not_found": len(bad_lines), "examples": bad_lines[:15]}
        if bad_lines:
            warn.append(f"조각 본문 {len(bad_lines)}/{n_lines}줄이 원문 txt 에서 그대로 찾아지지 않음(examples 참고)")
        for r in gold_rows:
            code = r["gold"].split("-")[0]
            r["evidence_in_original"] = bool(r["evidence"] and code in src and strip_annot(r["evidence"]) in src[code])
            if r["evidence"] and code in src and not r["evidence_in_original"]:
                errs.append(f"{r['q']}: evidence {r['evidence']!r} 가 법령 원문 txt 에 없음")

    # 검증기 호환
    res = Result()
    cits = [{"doc_id": r["gold"], "article": laws[r["gold"]].article, "purpose": "법적 근거",
             "quote": r["evidence"] or ""} for r in gold_rows if r["exists"]]
    check_citations(cits, res, DEFAULT_REGISTRY, laws)
    rep["validator_citations"] = {"n": len(cits), "issues": [i.code for i in res.issues]}
    if res.issues:
        errs.append(f"검증기 인용 확인 실패 {len(res.issues)}건: {Counter(i.code for i in res.issues)}")

    rep["gold"] = gold_rows
    rep["errors"], rep["warnings"] = errs, warn
    rep["ok"] = not errs
    txt = json.dumps(rep, ensure_ascii=False, indent=2)
    if a.out:
        Path(a.out).write_text(txt + "\n", "utf-8")
    print(json.dumps({k: rep[k] for k in ("kb_version", "n_chunks", "n_articles", "by_law", "n_questions", "n_gold_refs",
                                           "n_gold_unique", "validator_citations", "ok")}, ensure_ascii=False))
    if "original_check" in rep:
        print("original_check", json.dumps({k: v for k, v in rep["original_check"].items() if k != "examples"}))
    for e in errs:
        print("ERROR", e)
    for w in warn:
        print("WARN ", w)
    return 0 if not errs else 1


if __name__ == "__main__":
    raise SystemExit(main())
