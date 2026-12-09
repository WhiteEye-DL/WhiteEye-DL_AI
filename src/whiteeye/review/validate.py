"""AI 심사 의견 · 보고서 서술 검증기 (팀 합의 전 초안).

LLM 이 쓴 문장을 담당자에게 보여 주기 전에 프로그램으로 확인한다. 검증을 통과하지 못한 문장은 화면에
'검증 실패'로 표시하거나 템플릿 문장으로 바꾼다(정책은 서비스 쪽에서 정함).

확인 항목
1. 형식: 필수 키 · 의견 라벨 · case_id
2. 거래 ID: 문장에 나온 거래 ID 가 이 사례에 있고, 그 문장의 refs 로 연결되어 있는가
3. 숫자 연결: 문장의 숫자가 refs 가 가리키는 값과 같은가.
   - 입력 어딘가에 있는 숫자라도 다른 거래 · 다른 필드의 값이면 '잘못 연결'로 잡는다
     (예: B 거래 금액을 A 거래 금액이라고 쓴 경우)
   - 심사 기준 문장에서는 그 기준의 팀 정의 수치(24시간 · 3곳 · 5배 등)도 허용
4. 날짜 · 시각: 문장의 날짜 · 시각이 refs 거래의 timestamp 와 같은가
5. 심사 기준: 해당한다고 쓴 기준이 CaseFacts 에서 실제로 met=True 인가
6. 인용: 등록된 문서 · 조항인가. 해외 자료를 '법적 근거'로 쓰지 않았는가. 원문 인용이 허용되지 않은 자료를 인용하지 않았는가
7. 표현: 범죄 · 자금세탁을 단정하는 표현, 정답 라벨 · 패턴 정보 노출

출력 형식(LLM 에게 요구하는 JSON)
{
  "case_id": "...",
  "facts":    [{"text": "...", "refs": ["tx:TX1.amount_paid", ...]}],
  "criteria": [{"id": 1, "text": "...", "refs": ["crit:1.n_receivers", ...]}],
  "citations":[{"doc_id": "특금법", "article": "제4조제1항", "purpose": "보고 절차", "quote": ""}],
  "additional_checks": ["..."],
  "opinion": "추가 검토 권고"
}
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from .kb_laws import CHUNK_ID_RE, LawChunk, quote_in_chunk
from .kb_registry import DEFAULT_REGISTRY, KBDoc, norm_article
from .schema import CRITERIA, OPINION_LABELS, CaseFacts

REQUIRED_KEYS = {"case_id": str, "facts": list, "criteria": list, "citations": list,
                 "additional_checks": list, "opinion": str}

# 단정 표현 · 라벨 노출 (부분 문자열 기준, 필요하면 팀이 늘린다)
ASSERTIVE = ("자금세탁이 확실", "자금세탁으로 확정", "자금세탁입니다", "자금세탁이다", "범죄로 확정", "범죄입니다",
             "범죄가 확실", "불법 자금이 확실", "반드시 보고해야", "보고 대상으로 확정")
LABEL_LEAK = ("true_label", "is_laundering", "정답 라벨", "실제 라벨", "pattern_id", "group_id", "패턴 번호",
              "라벨상 자금세탁", "라벨이 1")
LEGAL_BASIS_PURPOSES = ("법적 근거", "보고 근거", "의무 근거", "법령 근거")

DT_RE = re.compile(r"(\d{4})[-./](\d{1,2})[-./](\d{1,2})(?:[ T](\d{1,2}):(\d{2}))?")
NUM_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*(%|퍼센트)?")


@dataclass
class Issue:
    code: str
    where: str
    message: str
    severity: str = "error"


@dataclass
class Result:
    issues: list[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    def codes(self) -> list[str]:
        return [i.code for i in self.issues]

    def add(self, code, where, msg, severity="error"):
        self.issues.append(Issue(code, where, msg, severity))


# ---------------------------------------------------------------------------- 숫자 처리

def _numbers(text: str) -> list[tuple[float, int, bool, str]]:
    """(값, 소수 자릿수, 퍼센트 여부, 원문) — 날짜 · 시각 부분은 미리 지운 텍스트를 넣는다."""
    out = []
    for m in NUM_RE.finditer(text):
        whole, frac, pct = m.group(1), m.group(2) or "", m.group(3)
        v = float(whole.replace(",", "") + frac)
        out.append((v, max(len(frac) - 1, 0), bool(pct), m.group(0).strip()))
    return out


def _matches(x: float, decimals: int, pct: bool, value: Any) -> bool:
    """문장 숫자 x 가 값 value 를 (표시 자릿수 반올림 범위 안에서) 나타내는가."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and math.isnan(value)):
        return False
    cands = [float(value)]
    if pct:
        cands.append(float(value) * 100)
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    return any(abs(x - c) <= max(tol, 1e-9 * abs(c)) for c in cands)


def _strip_datetimes(text: str) -> tuple[str, list[tuple[str, str | None]]]:
    found = []

    def rep(m):
        y, mo, d, h, mi = m.groups()
        found.append((f"{int(y):04d}-{int(mo):02d}-{int(d):02d}", f"{int(h):02d}:{mi}" if h else None))
        return " "
    return DT_RE.sub(rep, text), found


def _tx_tokens(text: str, known: set[str], pattern: re.Pattern | None) -> set[str]:
    toks = {t for t in known if re.search(rf"(?<![\w-]){re.escape(t)}(?![\w-])", text)}
    if pattern is not None:
        toks |= set(pattern.findall(text))
    return toks


# ---------------------------------------------------------------------------- 문장 검증

def check_statement(text: str, refs: list[str], facts: CaseFacts, where: str, res: Result,
                    allowed_constants: dict[str, float] | None = None, tx_pattern: re.Pattern | None = None) -> None:
    allowed_constants = allowed_constants or {}
    vals: dict[str, Any] = {}
    for r in refs:
        try:
            vals[r] = facts.resolve(r)
        except (KeyError, ValueError):
            res.add("UNKNOWN_REF", where, f"이 사례에 없는 ref: {r}")
    txs = facts.txs()

    # 거래 ID
    ref_tx = {r.split(":", 1)[1].rsplit(".", 1)[0] for r in vals if r.startswith("tx:")}
    for t in _tx_tokens(text, set(txs), tx_pattern):
        if t not in txs:
            res.add("UNKNOWN_TX_ID", where, f"이 사례에 없는 거래 ID {t}")
        elif t not in ref_tx:
            res.add("TX_NOT_LINKED", where, f"거래 ID {t} 가 문장에 있지만 refs 에 그 거래의 값이 없음")

    # 날짜 · 시각
    body, dts = _strip_datetimes(text)
    ref_times = [str(v) for r, v in vals.items() if r.endswith(".timestamp")]
    for d, hm in dts:
        if not any(t.startswith(d) and (hm is None or t[11:16] == hm) for t in ref_times):
            res.add("DATETIME_MISMATCH", where, f"날짜·시각 {d} {hm or ''} 이(가) 연결된 거래 시각과 다름")

    # 숫자 — 집계 이름에 적힌 기간(agg:..._24h → 24)은 그 집계를 인용한 문장에서 허용
    allowed_constants = dict(allowed_constants)
    for r in vals:
        if r.startswith("agg:"):
            for n, _u in re.findall(r"_(\d+)(h|m|d)(?:_|$)", r):
                allowed_constants[f"{r}#window"] = float(n)
    everything = facts.all_values()
    for x, dec, pct, raw in _numbers(body):
        if any(_matches(x, dec, pct, v) for v in vals.values()):
            continue
        if any(_matches(x, dec, pct, v) for v in allowed_constants.values()):
            continue
        other = [r for r, v in everything.items() if r not in vals and _matches(x, dec, pct, v)]
        if other:
            res.add("MISBOUND_NUMBER", where, f"'{raw}' 는 {other[:3]} 의 값인데 이 문장의 refs {list(vals)[:4]} 와 다름")
        else:
            res.add("UNBOUND_NUMBER", where, f"'{raw}' 가 어떤 사례 값과도 맞지 않음(LLM 이 만든 숫자일 수 있음)")

    for p in ASSERTIVE:
        if p in text:
            res.add("ASSERTIVE", where, f"단정 표현 '{p}' — AI 는 판단 보조만 함")
    low = text.lower()
    for p in LABEL_LEAK:
        if p.lower() in low:
            res.add("LABEL_LEAK", where, f"정답 · 패턴 정보 노출 의심 '{p}'")


def _criterion_constants(cid: int) -> dict[str, float]:
    th = CRITERIA.get(cid, {}).get("thresholds", {})
    return {k: float(v) for k, v in th.items()}


def _article_matches(cited: str, chunk_article: str) -> bool:
    """인용 조항이 조각의 조와 같은가. `제4조` 조각에 `제4조제1항`은 허용, `제4조의2`는 다른 조."""
    a, b = norm_article(cited), norm_article(chunk_article)
    return a.startswith(b) and (len(a) == len(b) or a[len(b)] == "제")


def check_law_citation(c: dict, where: str, res: Result, laws: dict[str, LawChunk]) -> None:
    """국내 법령 인용: doc_id = 지식베이스 조각 ID(laws.jsonl). 조 · 인용문을 조각 원문과 대조한다."""
    doc_id = str(c.get("doc_id", ""))
    ch = laws.get(doc_id)
    if ch is None:
        res.add("CITATION_UNKNOWN_DOC", where, f"지식베이스에 없는 조각 {doc_id!r}")
        return
    art = c.get("article")
    if art and not _article_matches(str(art), ch.article):
        res.add("CITATION_ARTICLE_MISMATCH", where, f"{doc_id} 는 {ch.article} 조각인데 {art!r} 로 인용")
    q = c.get("quote")
    if q and not quote_in_chunk(str(q), ch):
        res.add("CITATION_QUOTE_MISMATCH", where, f"인용문이 {doc_id} 원문에 없음")


def check_citations(cits: list[dict], res: Result, registry: dict[str, KBDoc],
                    laws: dict[str, LawChunk] | None = None) -> None:
    for i, c in enumerate(cits):
        where = f"citations[{i}]"
        doc_id = str(c.get("doc_id", ""))
        if laws is not None and CHUNK_ID_RE.match(doc_id):
            check_law_citation(c, where, res, laws)
            continue
        doc = registry.get(doc_id)
        if doc is not None and laws is not None and doc.jurisdiction == "KR":
            res.add("CITATION_UNKNOWN_DOC", where, f"국내 법령은 지식베이스 조각 ID 로 인용(예: FTRA_Act-제4조-1): {doc_id!r}")
            continue
        if doc is None:
            res.add("CITATION_UNKNOWN_DOC", where, f"등록되지 않은 문서 {c.get('doc_id')!r}")
            continue
        art = c.get("article")
        if doc.articles is not None:
            if not art or norm_article(str(art)) not in doc.articles:
                res.add("CITATION_UNKNOWN_ARTICLE", where, f"{doc.doc_id} 의 확인된 조항이 아님: {art!r}")
        purpose = str(c.get("purpose", ""))
        if doc.jurisdiction != "KR" and any(p in purpose for p in LEGAL_BASIS_PURPOSES):
            res.add("FOREIGN_AS_LEGAL_BASIS", where, f"{doc.doc_id}({doc.jurisdiction}) 는 국내 법적 근거가 아님(참고 자료로만 인용)")
        if c.get("quote") and not doc.verbatim:
            res.add("VERBATIM_NOT_ALLOWED", where, f"{doc.doc_id} 는 원문 인용 불가(요약 + 링크만)")


def validate_opinion(op: dict, facts: CaseFacts, registry: dict[str, KBDoc] | None = None,
                     tx_pattern: str | None = r"\bTX-?\d+\b", laws: dict[str, LawChunk] | None = None) -> Result:
    """laws(kb_laws.load_laws)를 주면 국내 법령 인용은 지식베이스 조각 ID 로만 받고 조 · 인용문을 원문과 대조한다.
    주지 않으면 kb_registry 의 임시 목록(조항 단위)으로 확인한다."""
    registry = registry or DEFAULT_REGISTRY
    pat = re.compile(tx_pattern) if tx_pattern else None
    res = Result()
    for k, t in REQUIRED_KEYS.items():
        if k not in op:
            res.add("SCHEMA_MISSING", k, "필수 키 없음")
        elif not isinstance(op[k], t):
            res.add("SCHEMA_TYPE", k, f"{t.__name__} 이어야 함")
    if not res.ok:
        return res
    if op["case_id"] != facts.case_id:
        res.add("CASE_ID_MISMATCH", "case_id", f"{op['case_id']} != {facts.case_id}")
    if op["opinion"] not in OPINION_LABELS:
        res.add("OPINION_LABEL", "opinion", f"허용 값: {OPINION_LABELS}")

    for i, s in enumerate(op["facts"]):
        check_statement(str(s.get("text", "")), list(s.get("refs", [])), facts, f"facts[{i}]", res, tx_pattern=pat)
    for i, s in enumerate(op["criteria"]):
        where = f"criteria[{i}]"
        try:
            cid = int(s.get("id"))
        except (TypeError, ValueError):
            res.add("CRITERION_UNKNOWN", where, f"기준 번호 {s.get('id')!r}")
            continue
        got = facts.criterion(cid)
        if cid not in CRITERIA:
            res.add("CRITERION_UNKNOWN", where, f"기준 번호 {cid}")
        elif got is None or not got.met:
            res.add("CRITERION_NOT_MET", where, f"기준 {cid}({CRITERIA[cid]['name']}) 는 이 거래에서 해당하지 않음")
        check_statement(str(s.get("text", "")), list(s.get("refs", [])), facts, where, res,
                        allowed_constants=_criterion_constants(cid), tx_pattern=pat)
    for i, t in enumerate(op["additional_checks"]):
        check_statement(str(t), [], facts, f"additional_checks[{i}]", res, tx_pattern=pat)
    check_citations(op["citations"], res, registry, laws)
    if not op["citations"]:
        res.add("NO_CITATION", "citations", "인용 근거 없음", severity="warning")
    return res
