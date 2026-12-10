"""지식베이스 조각 ID 인용 확인 (합성 조각 2개, 실제 파일 없이 실행)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from whiteeye.review.kb_laws import load_laws  # noqa: E402
from whiteeye.review.kb_registry import DEFAULT_REGISTRY  # noqa: E402
from whiteeye.review.validate import Result, check_citations  # noqa: E402


@pytest.fixture()
def laws(tmp_path):
    rows = [
        {"id": "FTRA_Rep-제3조-1", "law": "보고 및 감독규정", "no": "고시", "effective": "2026-10-02", "chapter": "",
         "article": "제3조", "title": "보고 시기", "part": 1, "parts": 1, "note": "",
         "text": "보고 및 감독규정 제3조(보고 시기) 보고 대상으로 결정한 날부터\n3영업일 이내에 보고하여야 한다."},
        {"id": "FTRA_Act-제4조의2-1", "law": "특정금융정보법", "no": "법률", "effective": "2026-10-02", "chapter": "",
         "article": "제4조의2", "title": "고액 현금거래 보고", "part": 1, "parts": 1, "note": "",
         "text": "특정금융정보법 제4조의2(고액 현금거래 보고) 30일 이내에 보고하여야 한다."},
    ]
    p = tmp_path / "laws.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), "utf-8")
    return load_laws(p)


def codes(cits, laws):
    r = Result()
    check_citations(cits, r, DEFAULT_REGISTRY, laws)
    return [i.code for i in r.issues]


def test_chunk_citation_ok(laws):
    assert codes([{"doc_id": "FTRA_Rep-제3조-1", "article": "제3조", "purpose": "법적 근거",
                   "quote": "결정한 날부터 3영업일 이내"}], laws) == []  # 줄바꿈 · 공백 차이는 허용


def test_chunk_citation_errors(laws):
    got = codes([
        {"doc_id": "FTRA_Rep-제9조-1", "purpose": "법적 근거"},
        {"doc_id": "FTRA_Rep-제3조-1", "article": "제4조", "purpose": "법적 근거"},
        {"doc_id": "FTRA_Act-제4조의2-1", "article": "제4조", "purpose": "법적 근거"},
        {"doc_id": "FTRA_Rep-제3조-1", "purpose": "법적 근거", "quote": "5영업일 이내"},
    ], laws)
    assert got == ["CITATION_UNKNOWN_DOC", "CITATION_ARTICLE_MISMATCH", "CITATION_ARTICLE_MISMATCH",
                   "CITATION_QUOTE_MISMATCH"]


def test_article_with_paragraph_ok(laws):
    assert codes([{"doc_id": "FTRA_Act-제4조의2-1", "article": "제4조의2 제1항", "purpose": "법적 근거"}], laws) == []


def test_old_domestic_alias_rejected_when_kb_loaded(laws):
    assert codes([{"doc_id": "특금법", "article": "제4조제1항", "purpose": "법적 근거"}], laws) == ["CITATION_UNKNOWN_DOC"]
    # 해외 자료는 그대로 임시 목록으로 확인
    assert codes([{"doc_id": "FATF_PML_2018", "purpose": "법적 근거"}], laws) == ["FOREIGN_AS_LEGAL_BASIS"]


def test_duplicate_id_rejected(tmp_path):
    r = {"id": "AML_CFT-제77조-1", "law": "자금세탁방지 업무규정", "no": "", "effective": "", "article": "제77조",
         "title": "", "part": 1, "parts": 1, "text": "x"}
    p = tmp_path / "dup.jsonl"
    p.write_text("\n".join([json.dumps(r, ensure_ascii=False)] * 2), "utf-8")
    with pytest.raises(ValueError):
        load_laws(p)
