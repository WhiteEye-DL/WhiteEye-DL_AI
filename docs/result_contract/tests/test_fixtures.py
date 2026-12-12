"""fixture 묶음이 통과하는지, 일부러 틀린 묶음을 어느 층이 막는지."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

import make_fixtures
from contract_check import PARTS, bundles, check_bundle, read_bundle

HERE = Path(__file__).resolve().parents[1]
FIX = HERE / "fixtures"
ORIGINAL_MAX_TX = 5_078_344          # HI-Small 원본 마지막 행 번호


def load(stem):
    return read_bundle(FIX / f"fixture_{stem}.manifest.json")


def test_four_sets_pass_all_layers():
    found = bundles(FIX)
    assert len(found) == 4
    seen = set()
    for p in found:
        m, metrics, cases = read_bundle(p)
        assert check_bundle(m, metrics, cases) == {"schema": [], "validate": [], "extra": []}, p.name
        assert metrics and cases
        seen.add((m["scenario"], m["status"]))
    assert seen == {("A", "preliminary"), ("A", "not_run"), ("B1", "not_run"), ("C-ref", "reference")}


def test_fixtures_cannot_be_mistaken_for_results():
    for p in bundles(FIX):
        m, metrics, cases = read_bundle(p)
        assert p.name.startswith("fixture_") and "FIXTURE" in m["run_id"] and m["notes"].startswith("FIXTURE")
        assert all("FIXTURE" in r["run_id"] for r in metrics + cases)
        assert all(c["tx_id"] > ORIGINAL_MAX_TX for c in cases)


def test_same_cases_in_every_set():
    """S2 는 같은 거래를 묶음끼리 이어 붙인다."""
    sets = [{(c["tx_id"], c["day"]) for c in read_bundle(p)[2]} for p in bundles(FIX)]
    assert all(s == sets[0] for s in sets)


def test_fixtures_are_reproducible():
    for rid, b in make_fixtures.build().items():
        stem = rid.removeprefix("FIXTURE-").replace("-", "_")
        assert [b[p] for p in PARTS] == list(load(stem))


A, NR, C = "A_preliminary", "A_not_run", "Cref_reference"


def setv(where, key, value, row=0):
    def f(b):
        target = b[where] if where == 0 else b[where][row]
        target[key] = value
    return f


def drop(where, key):
    return lambda b: (b[where] if where == 0 else b[where][0]).pop(key)


# (이름, 원본, 바꾸기, 막아야 하는 층)
BAD = [
    ("은행 ID 정수", A, setv(1, "bank_id", 70), {"schema", "validate"}),
    ("C-ref 를 확정으로", C, setv(0, "status", "final"), {"validate"}),
    ("시나리오 이름 C", C, setv(0, "scenario", "C"), {"schema", "validate"}),
    ("다른 run 의 행이 섞임", A, setv(1, "run_id", "other"), {"validate"}),
    ("미실행인데 AP", NR, setv(1, "ap", 0.5), {"validate"}),
    ("미실행인데 순위", NR, setv(2, "rank_in_bank", 3), {"validate"}),
    ("A 사례에 전체 순위", A, setv(2, "rank_global", 1029), {"validate"}),
    ("사례에 정답 라벨", A, setv(2, "is_laundering", 1), {"schema", "validate"}),
    ("사례에 패턴 ID", A, setv(2, "pattern_id", 3), {"schema", "validate"}),
    ("필수 칸 빠짐", A, drop(0, "data_version"), {"schema", "validate"}),
    ("Test 날짜 9/9", A, setv(1, "day", "2022-09-09"), {"schema"}),
    ("K = 0", A, setv(1, "k", 0), {"schema"}),
    ("tx_id 문자열", A, setv(2, "tx_id", "900000000"), {"schema"}),
    ("시드가 문자열", A, setv(0, "seeds", ["42"]), {"schema"}),
    ("TP + FP ≠ 검토 건수", A, setv(1, "n_fp", 9999), {"validate"}),
    # 아래는 스키마와 validate_results 둘 다 통과해 extra 만 막는 것이 남아 있다(AI #11 4c4ee8f 이후 일부는 validate 도 막음)
    ("재현율이 건수와 안 맞음", A, setv(1, "recall_at_k", 0.99), {"validate", "extra"}),
    ("모델 이름이 manifest 와 다름", A, setv(1, "model_id", "E4-GNN"), {"extra"}),
    ("행 status 가 manifest 와 다름", A, setv(1, "status", "final"), {"extra"}),
    ("A 사례에 전체 시야 범위", A, setv(2, "observation_scope", "all_banks"), {"extra"}),
    ("A 묶음에 C-ref 사례", A, setv(2, "scenario", "C-ref"), {"validate", "extra"}),
    ("순위와 in_top_k 모순", A, setv(2, "in_top_k", None), {"extra"}),
    ("후보 수가 manifest 와 다름", A, setv(0, "candidate_count", 99452), {"validate", "extra"}),
    ("실행했는데 건수 비움", A, setv(1, "n_tp", None), {"validate", "extra"}),
    ("시간대 없는 생성 시각", A, setv(0, "created_at", "2026-12-12 12:00"), {"extra"}),
]


@pytest.mark.parametrize("name,stem,change,layers", BAD, ids=[b[0] for b in BAD])
def test_wrong_bundle_is_rejected_by_layer(name, stem, change, layers):
    b = copy.deepcopy(list(load(stem)))
    change(b)
    got = {layer for layer, issues in check_bundle(*b).items() if issues}
    assert layers <= got
    if layers == {"extra"}:
        assert got == {"extra"}, "스키마 · validate_results 가 막게 됐으면 이 표를 고칠 것"


def test_cli_exit_codes(tmp_path):
    run = lambda d: subprocess.run([sys.executable, "-B", str(HERE / "contract_check.py"), str(d)],  # noqa: E731
                                   capture_output=True, text=True, encoding="utf-8")
    assert run(FIX).returncode == 0
    m, metrics, cases = load(A)
    metrics[0]["bank_id"] = 70
    for part, obj in zip(PARTS, (m, metrics, cases)):
        (tmp_path / f"bad.{part}.json").write_text(json.dumps(obj), "utf-8")
    r = run(tmp_path)
    assert r.returncode == 1 and "bank_id" in r.stdout
    (tmp_path / "empty").mkdir()
    assert run(tmp_path / "empty").returncode == 1          # 검사할 것이 없으면 통과가 아님
