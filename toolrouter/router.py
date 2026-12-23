"""The router: narrow a large catalog to the few tools an agent should see."""

from __future__ import annotations

from dataclasses import dataclass, field

from .catalog import Tool, ToolCatalog
from .retrievers import BM25Retriever, Retriever


@dataclass
class RouteResult:
    """What the router decided for one request."""

    query: str
    tools: list[Tool]
    scores: dict[str, float]
    pinned: list[str] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tools]


class Router:
    """Selects the top-k tools for a request.

    ``always_include`` lists tools that are sent on every call (for example a
    ``search_tools`` fallback, or the handful of tools used on most requests).
    They do not count against ``k``.

    ``min_score`` drops tools whose score is too low to be a real match, so a
    vague request gets fewer tools instead of five random ones.
    """

    def __init__(
        self,
        catalog: ToolCatalog,
        retriever: Retriever | None = None,
        k: int = 5,
        always_include: list[str] | None = None,
        min_score: float = 0.0,
    ) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        self.catalog = catalog
        self.retriever = retriever or BM25Retriever()
        self.k = k
        self.min_score = min_score
        self.always_include = list(always_include or [])
        for name in self.always_include:
            if name not in catalog:
                raise KeyError(f"always_include tool not in catalog: {name!r}")
        self.retriever.index(catalog)

    def route(self, query: str) -> RouteResult:
        ranked = self.retriever.score(query)
        scores = dict(ranked)
        chosen: list[str] = []
        for name, score in ranked:
            if len(chosen) >= self.k:
                break
            if name in self.always_include:
                continue
            if score <= self.min_score:
                break
            chosen.append(name)
        names = self.always_include + chosen
        return RouteResult(
            query=query,
            tools=[self.catalog.get(n) for n in names],
            scores=scores,
            pinned=list(self.always_include),
        )
