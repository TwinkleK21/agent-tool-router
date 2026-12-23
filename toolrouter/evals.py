"""Measure whether the right tool reaches the model.

A routing layer moves the failure from "the model couldn't see the tool" to
"the retriever didn't surface the tool". That is only an improvement if you
measure it. This module runs labeled requests through a router and reports
recall@k, mean reciprocal rank, and the misses worth reading.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .router import Router


@dataclass(frozen=True)
class EvalCase:
    query: str
    expected: str  # name of the tool that should be selected


@dataclass
class Miss:
    query: str
    expected: str
    got: list[str]
    expected_rank: int | None  # 1-based rank in the full ranking, None if unscored


@dataclass
class EvalReport:
    k: int
    total: int
    hits: int
    mrr: float
    misses: list[Miss] = field(default_factory=list)

    @property
    def recall_at_k(self) -> float:
        return self.hits / self.total if self.total else 0.0

    def summary(self) -> str:
        lines = [
            f"cases: {self.total}",
            f"recall@{self.k}: {self.recall_at_k:.1%} ({self.hits}/{self.total})",
            f"MRR: {self.mrr:.3f}",
        ]
        if self.misses:
            lines.append(f"misses ({len(self.misses)}):")
            for m in self.misses:
                rank = "not ranked" if m.expected_rank is None else f"rank {m.expected_rank}"
                lines.append(f"  - {m.query!r}: expected {m.expected} ({rank}), got {m.got}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "k": self.k,
            "total": self.total,
            "hits": self.hits,
            "recall_at_k": self.recall_at_k,
            "mrr": self.mrr,
            "misses": [m.__dict__ for m in self.misses],
        }


def load_cases(path: str | Path) -> list[EvalCase]:
    """Read JSONL lines of ``{"query": ..., "expected": ...}``."""
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            item = json.loads(line)
            cases.append(EvalCase(item["query"], item["expected"]))
    return cases


def evaluate(router: Router, cases: list[EvalCase]) -> EvalReport:
    """Run every case through ``router`` and score the results."""
    for case in cases:
        if case.expected not in router.catalog:
            raise KeyError(f"eval expects unknown tool {case.expected!r}")

    hits = 0
    rr_sum = 0.0
    misses: list[Miss] = []
    for case in cases:
        result = router.route(case.query)
        ranked = [name for name, _ in router.retriever.score(case.query)]
        rank = ranked.index(case.expected) + 1 if case.expected in ranked else None
        if rank is not None:
            rr_sum += 1.0 / rank
        if case.expected in result.names:
            hits += 1
        else:
            misses.append(Miss(case.query, case.expected, result.names, rank))

    total = len(cases)
    return EvalReport(
        k=router.k,
        total=total,
        hits=hits,
        mrr=rr_sum / total if total else 0.0,
        misses=misses,
    )
