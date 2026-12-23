"""Catch tool descriptions a retriever cannot use.

Most routing failures are description problems: two tools that say the same
thing, a description too short to match anything, or a name that hides what
the tool does. Fixing these before adding retrieval is cheaper than tuning.
"""

from __future__ import annotations

from dataclasses import dataclass

from .catalog import ToolCatalog
from .text import jaccard, tokenize


@dataclass(frozen=True)
class LintIssue:
    severity: str  # "error" or "warning"
    code: str
    tools: tuple[str, ...]
    message: str

    def __str__(self) -> str:
        names = ", ".join(self.tools)
        return f"[{self.severity}] {self.code} ({names}): {self.message}"


def lint_catalog(
    catalog: ToolCatalog,
    min_words: int = 6,
    overlap_threshold: float = 0.7,
) -> list[LintIssue]:
    """Return problems that will hurt retrieval, most severe first."""
    issues: list[LintIssue] = []
    token_sets: dict[str, set[str]] = {}

    for tool in catalog:
        words = tool.description.split()
        if not tool.description.strip():
            issues.append(LintIssue("error", "empty-description", (tool.name,),
                                    "tool has no description; a retriever cannot find it"))
        elif len(words) < min_words:
            issues.append(LintIssue("warning", "short-description", (tool.name,),
                                    f"description has {len(words)} words; say what it does and when to use it"))
        if tool.owner is None:
            issues.append(LintIssue("warning", "no-owner", (tool.name,),
                                    "no owner; nobody is accountable for keeping the description accurate"))
        token_sets[tool.name] = set(tokenize(tool.description))

    names = list(token_sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if not token_sets[a] or not token_sets[b]:
                continue
            sim = jaccard(token_sets[a], token_sets[b])
            if sim >= 0.95:
                issues.append(LintIssue("error", "duplicate-description", (a, b),
                                        "descriptions are effectively identical; merge or differentiate"))
            elif sim >= overlap_threshold:
                issues.append(LintIssue("warning", "overlapping-description", (a, b),
                                        f"descriptions overlap {sim:.0%}; say how they differ"))

    order = {"error": 0, "warning": 1}
    issues.sort(key=lambda x: (order[x.severity], x.code, x.tools))
    return issues
