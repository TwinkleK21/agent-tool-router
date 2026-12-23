"""Retrievers rank tools against a request.

``BM25Retriever`` needs no dependencies and is a strong baseline for tool
descriptions. To use embeddings instead, implement ``Retriever`` with your
own model; the router and eval harness do not care which you use.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import Counter

from .catalog import ToolCatalog
from .text import tokenize


class Retriever(ABC):
    """Ranks every tool in a catalog for a query."""

    @abstractmethod
    def index(self, catalog: ToolCatalog) -> None:
        """Build whatever index the retriever needs."""

    @abstractmethod
    def score(self, query: str) -> list[tuple[str, float]]:
        """Return ``(tool_name, score)`` for all tools, highest score first."""


class BM25Retriever(Retriever):
    """Okapi BM25 over tool name, description and tags."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[tuple[str, Counter[str], int]] = []
        self._idf: dict[str, float] = {}
        self._avg_len = 0.0

    def index(self, catalog: ToolCatalog) -> None:
        self._docs = []
        df: Counter[str] = Counter()
        for tool in catalog:
            tokens = tokenize(tool.search_text())
            counts = Counter(tokens)
            self._docs.append((tool.name, counts, len(tokens)))
            df.update(counts.keys())
        n = len(self._docs)
        if n == 0:
            self._idf, self._avg_len = {}, 0.0
            return
        self._avg_len = sum(length for _, _, length in self._docs) / n
        self._idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    def score(self, query: str) -> list[tuple[str, float]]:
        if not self._docs:
            raise RuntimeError("index() must be called before score()")
        q_terms = tokenize(query)
        results = []
        for name, counts, length in self._docs:
            s = 0.0
            for term in q_terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                idf = self._idf.get(term, 0.0)
                norm = tf + self.k1 * (1 - self.b + self.b * length / (self._avg_len or 1))
                s += idf * tf * (self.k1 + 1) / norm
            results.append((name, s))
        # Stable order: score desc, then name, so ties are deterministic.
        results.sort(key=lambda item: (-item[1], item[0]))
        return results
