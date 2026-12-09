"""심사 · 보고 지원의 입력(CaseFacts)과 AI 출력(심사 의견) 구조 — 팀 합의 전 초안.

원칙
- 거래 사실(금액 · 시각 · 계좌 · 횟수 · 합계)은 SQL · Python 으로 계산해 CaseFacts 에 담는다. LLM 은 계산하지 않는다.
- LLM 출력의 숫자 · 거래 ID 는 반드시 CaseFacts 의 특정 값(ref)에 연결한다. 연결 규칙은 validate.py.
- 정답 라벨 · split · 패턴/그룹 ID 는 CaseFacts 에 넣지 않는다(BE contracts.FORBIDDEN_COLUMNS 와 같은 규칙).

ref 문법 (값 하나를 가리키는 문자열)
  tx:<tx_id>.<field>        거래 사실 (field 는 TxFact 의 필드 이름)
  agg:<name>                미리 계산한 집계값 (예: agg:sender_out_24h_total)
  crit:<id>.<key>           심사 기준 계산값 (예: crit:1.n_receivers)
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

# BE whiteeye_be/contracts.py TXN_COLUMNS 와 같은 이름
TX_FIELDS = ("tx_id", "timestamp", "sender", "receiver", "amount_paid", "payment_currency",
             "amount_received", "receiving_currency", "payment_format")
FORBIDDEN_KEYS = {"true_label", "is_laundering", "split", "pattern_id", "group_id", "pattern_type"}

# 심사 기준 정의 — 수치는 팀이 정한 조건이며 법령 · 감독 기준이 아니다.
# ①~④ 는 BE whiteeye_be/criteria.py (12/9) 구현값, ⑤ 는 이재혁 제안(12/9 #04, 합의 전).
CRITERIA: dict[int, dict[str, Any]] = {
    1: {"name": "분산 송금", "status": "BE 구현", "thresholds": {"window_hours": 24, "min_receivers": 3}},
    2: {"name": "입금 후 송금", "status": "BE 구현", "thresholds": {"window_hours": 24, "min_ratio": 0.5}},
    3: {"name": "연쇄 이동", "status": "BE 구현", "thresholds": {"window_hours": 24, "min_depth": 3}},
    4: {"name": "금액 급증", "status": "BE 구현", "thresholds": {"multiple": 5}},
    5: {"name": "여러 계좌에서 모임", "status": "제안(합의 전)", "thresholds": {"window_hours": 24, "min_senders": 3}},
}

OPINION_LABELS = ("추가 검토 권고", "우선 검토 권고", "판단 보류", "특이사항 없음")


@dataclass(frozen=True)
class TxFact:
    tx_id: str
    timestamp: str            # "YYYY-MM-DD HH:MM"
    sender: str
    receiver: str
    amount_paid: float
    payment_currency: str
    amount_received: float
    receiving_currency: str
    payment_format: str


@dataclass(frozen=True)
class CriterionResult:
    id: int
    met: bool
    values: dict[str, float] = field(default_factory=dict)       # 예: {"n_receivers": 4}
    evidence_tx_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class RelatedTx:
    tx: TxFact
    relation: str             # "direct" | "2-hop"


@dataclass
class CaseFacts:
    case_id: str
    target: TxFact
    day: str
    score: float | None = None
    rank_in_day: int | None = None
    criteria: list[CriterionResult] = field(default_factory=list)
    related: list[RelatedTx] = field(default_factory=list)
    aggregates: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        bad = FORBIDDEN_KEYS & set(self.aggregates)
        if bad:
            raise ValueError(f"CaseFacts 에 넣으면 안 되는 값: {sorted(bad)}")
        ids = [self.target.tx_id] + [r.tx.tx_id for r in self.related]
        if len(ids) != len(set(ids)):
            raise ValueError("tx_id 중복")
        for c in self.criteria:
            if c.id not in CRITERIA:
                raise ValueError(f"알 수 없는 심사 기준 {c.id}")

    # ------------------------------------------------------------------ 조회
    def txs(self) -> dict[str, TxFact]:
        return {self.target.tx_id: self.target, **{r.tx.tx_id: r.tx for r in self.related}}

    def criterion(self, cid: int) -> CriterionResult | None:
        return next((c for c in self.criteria if c.id == cid), None)

    def resolve(self, ref: str) -> Any:
        """ref → 값. 없으면 KeyError."""
        kind, _, rest = ref.partition(":")
        if kind == "tx":
            tx_id, _, f = rest.rpartition(".")
            tx = self.txs()[tx_id]
            if f not in TX_FIELDS:
                raise KeyError(ref)
            return getattr(tx, f)
        if kind == "agg":
            return self.aggregates[rest]
        if kind == "crit":
            cid, _, key = rest.partition(".")
            c = self.criterion(int(cid))
            if c is None:
                raise KeyError(ref)
            return c.values[key]
        raise KeyError(ref)

    def all_values(self) -> dict[str, Any]:
        """모든 ref → 값 (숫자 오연결 탐지용)."""
        out: dict[str, Any] = {}
        for tx in self.txs().values():
            for f in fields(tx):
                out[f"tx:{tx.tx_id}.{f.name}"] = getattr(tx, f.name)
        for k, v in self.aggregates.items():
            out[f"agg:{k}"] = v
        for c in self.criteria:
            for k, v in c.values.items():
                out[f"crit:{c.id}.{k}"] = v
        return out
