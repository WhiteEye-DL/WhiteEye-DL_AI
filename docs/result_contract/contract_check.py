"""연구 결과 묶음(manifest · metrics · case_comparison) 검사 — 형식(공통 명세 스키마) + validate_results + 추가 대조.

  python contract_check.py <폴더>          # fixture_*.manifest.json 묶음 또는 <run_id>/manifest.json 묶음을 모두 검사
  환경 변수 WHITEEYE_AI_SRC(AI 저장소 src), WHITEEYE_SPEC_SCHEMAS(spec/schemas)로 위치를 바꿀 수 있다.

세 층으로 나눠 돌려준다: schema(JSON Schema), validate(AI bank_view.validate_results), extra(둘 다 안 보는 것).
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
AI_SRC = Path(os.environ.get("WHITEEYE_AI_SRC", HERE.parents[1] / "src"))
SCHEMAS = Path(os.environ.get("WHITEEYE_SPEC_SCHEMAS", HERE / "schemas"))
sys.path.insert(0, str(AI_SRC))

from jsonschema import Draft202012Validator  # noqa: E402

from whiteeye import bank_view as bv  # noqa: E402

PARTS = ("manifest", "metrics", "case_comparison")
SCOPE_OF = {"A": "bank_involved", "B1": "bank_plus_shared_stats", "C-ref": "all_banks"}
_EPS = 1e-9


def _schema(part: str) -> Draft202012Validator:
    return Draft202012Validator(json.loads((SCHEMAS / f"research_{part}.schema.json").read_text("utf-8")))


def schema_issues(manifest, metrics, cases) -> list[str]:
    out = []
    for part, rows in (("manifest", [manifest]), ("metrics", metrics), ("case_comparison", cases)):
        v = _schema(part)
        for i, r in enumerate(rows):
            out += [f"{part}[{i}] {'.'.join(map(str, e.absolute_path))}: {e.message}" for e in v.iter_errors(r)]
    return out


def extra_issues(manifest, metrics, cases) -> list[str]:
    """스키마와 validate_results 가 보지 않는 대조. 공통 명세 변경 제안이 아니라 우리 파일을 낼 때의 안전장치."""
    out = []
    m = manifest
    try:
        if datetime.fromisoformat(str(m.get("created_at"))).tzinfo is None:
            out.append("manifest: created_at 에 시간대 없음")
    except ValueError:
        out.append("manifest: created_at 이 날짜 시각이 아님")
    if m.get("status") != "not_run" and not m.get("seeds"):
        out.append("manifest: 실행한 결과인데 seeds 가 비어 있음")
    for name, rows in (("metrics", metrics), ("case_comparison", cases)):
        for i, r in enumerate(rows):
            for k in ("scenario", "model_id", "status"):
                if r.get(k) != m.get(k):
                    out.append(f"{name}[{i}]: {k} {r.get(k)!r} ≠ manifest {m.get(k)!r}")
    by_k: dict = {}
    for i, r in enumerate(metrics):
        w, k, day = f"metrics[{i}]", r.get("k"), r.get("day")
        if day in by_k.setdefault(k, {}):
            out.append(f"{w}: 같은 (K, 날짜) 중복")
        by_k[k][day] = r
        if r.get("status") == "not_run":
            continue
        n, p, rev, tp = (r.get(c) for c in ("n_candidates", "n_positives", "n_reviewed", "n_tp"))
        if None in (n, p, rev, tp):
            out.append(f"{w}: 실행한 결과인데 건수가 비어 있음")
            continue
        if tp > p or p > n:
            out.append(f"{w}: n_tp ≤ n_positives ≤ n_candidates 가 아님")
        if day != "all" and rev != min(k, n):
            out.append(f"{w}: n_reviewed ≠ min(K, 후보 수)")
        for col, den in (("recall_at_k", p), ("precision_at_k", rev)):
            want, got = (tp / den if den else None), r.get(col)
            if (want is None) != (got is None) or (want is not None and abs(want - got) > _EPS):
                out.append(f"{w}: {col} {got} 가 건수와 안 맞음({want})")
        want = rev / n if day == "all" and n else (k / n if n else None)
        if want is not None and (r.get("k_ratio") is None or abs(r["k_ratio"] - want) > _EPS):
            out.append(f"{w}: k_ratio 가 정의와 다름")
    for k, days in by_k.items():
        if "all" not in days or len(days) < 2:
            out.append(f"metrics: K={k} 에 날짜 행과 all 행이 모두 있어야 함")
            continue
        for c in ("n_candidates", "n_positives", "n_reviewed", "n_tp", "n_fp"):
            vals = [r.get(c) for d, r in days.items() if d != "all"]
            if None not in vals and days["all"].get(c) is not None and sum(vals) != days["all"][c]:
                out.append(f"metrics: K={k} {c} 의 all ≠ 날짜 합")
        if days["all"].get("n_candidates") != m.get("candidate_count"):
            out.append(f"metrics: K={k} all 후보 수 ≠ manifest.candidate_count")
    for i, c in enumerate(cases):
        w = f"case_comparison[{i}]"
        if c.get("observation_scope") != SCOPE_OF.get(c.get("scenario")):
            out.append(f"{w}: observation_scope 가 scenario 와 안 맞음")
        if c.get("status") == "not_run":
            continue
        r, g = c.get("rank_in_bank"), c.get("rank_global")
        if r is None or c.get("score") is None:
            out.append(f"{w}: 실행한 결과인데 순위 · 점수가 비어 있음")
        elif c.get("in_top_k") != (r <= c.get("k", 0)):
            out.append(f"{w}: in_top_k 가 순위 · K 와 안 맞음")
        if g is not None and r is not None and g < r:
            out.append(f"{w}: rank_global < rank_in_bank (전체 순위가 은행 안 순위보다 앞설 수 없음)")
    return out


def check_bundle(manifest, metrics, cases) -> dict[str, list[str]]:
    return {"schema": schema_issues(manifest, metrics, cases),
            "validate": bv.validate_results(manifest, metrics, cases),
            "extra": extra_issues(manifest, metrics, cases)}


def read_bundle(manifest_path: Path) -> tuple[dict, list, list]:
    """<이름>.manifest.json 또는 <폴더>/manifest.json 옆의 세 파일을 읽는다."""
    p = Path(manifest_path)
    return tuple(json.loads(p.with_name(p.name.replace("manifest", part)).read_text("utf-8")) for part in PARTS)


def bundles(folder: Path) -> list[Path]:
    return sorted([*Path(folder).glob("*.manifest.json"), *Path(folder).glob("*/manifest.json")])


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    found, bad = bundles(Path(sys.argv[1])), 0
    for p in found:
        res = check_bundle(*read_bundle(p))
        n = sum(map(len, res.values()))
        bad += bool(n)
        print("통과" if not n else "실패", p.name if p.name != "manifest.json" else p.parent.name)
        for layer, msgs in res.items():
            for msg in msgs:
                print(f"    [{layer}] {msg}")
    print(f"묶음 {len(found)}개 · 실패 {bad}개")
    return 1 if bad or not found else 0


if __name__ == "__main__":
    sys.exit(main())
