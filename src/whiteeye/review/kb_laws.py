"""RAG 지식베이스 법령 조각(laws.jsonl, 이재혁 작성)을 검증기에서 읽는다.

- 조각 ID: `<법령코드>-제N조[의M]-<조각번호>` 예) `FTRA_Rep-제3조-1`
- 법령코드: FTRA_Act(특금법) · FTRA_Enf(시행령) · FTRA_Rep(보고 및 감독규정) · AML_CFT(업무규정)
- 국내 법령 인용은 이 조각 ID 를 `doc_id` 로 쓴다(spec INTERFACE §3). 법령명 · 번호 · 시행일 · 조 · 제목은
  LLM 이 쓰지 않고 이 파일에서 가져온다.

검색 · 생성 코드는 여기 두지 않는다(이재혁 담당). 읽기와 대조만 한다.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

LAW_CODES = {"FTRA_Act": "특정금융정보법", "FTRA_Enf": "특정금융정보법 시행령",
             "FTRA_Rep": "보고 및 감독규정", "AML_CFT": "자금세탁방지 업무규정"}
CHUNK_ID_RE = re.compile(r"^(FTRA_Act|FTRA_Enf|FTRA_Rep|AML_CFT)-(제\d+조(?:의\d+)?)-(\d+)$")
REQUIRED = ("id", "law", "no", "effective", "article", "title", "part", "parts", "text")


@dataclass(frozen=True)
class LawChunk:
    id: str
    law: str
    no: str
    effective: str
    article: str
    title: str
    part: int
    parts: int
    text: str
    chapter: str = ""
    note: str = ""


def squash(s: str) -> str:
    """공백 · 줄바꿈을 모두 지운 비교용 문자열."""
    return re.sub(r"\s+", "", s)


def load_laws(path: str | Path) -> dict[str, LawChunk]:
    out: dict[str, LawChunk] = {}
    for n, line in enumerate(Path(path).read_text("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        d = json.loads(line)
        miss = [k for k in REQUIRED if k not in d]
        if miss:
            raise ValueError(f"{path}:{n} 필수 칸 없음 {miss}")
        if d["id"] in out:
            raise ValueError(f"{path}:{n} 조각 ID 중복 {d['id']}")
        out[d["id"]] = LawChunk(**{k: d[k] for k in REQUIRED}, chapter=d.get("chapter", ""), note=d.get("note", ""))
    return out


def kb_version(path: str | Path) -> str:
    """심사 의견 `generator.kb_version` 에 쓸 값: laws-<SHA-256 앞 12자리>."""
    return "laws-" + hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def quote_in_chunk(quote: str, chunk: LawChunk) -> bool:
    """인용문이 조각 원문의 연속 구간인지(공백 차이만 허용)."""
    q = squash(quote)
    return bool(q) and q in squash(chunk.text)
