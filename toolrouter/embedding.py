"""Embedding and hybrid retrieval with a model you supply.

This package ships no model. Pass any function that turns a list of strings
into vectors, for example a sentence-transformers model, an embeddings API,
or a local model served by Ollama.

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    retriever = EmbeddingRetriever(lambda texts: model.encode(texts).tolist())
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

from .catalog import ToolCatalog
from .retrievers import BM25Retriever, Retriever

EmbedFn = Callable[[Sequence[str]], Sequence[Sequence[float]]]


def _normalize(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class EmbeddingRetriever(Retriever):
    """Cosine similarity between the request and each tool's search text."""

    def __init__(self, embed: EmbedFn) -> None:
        self.embed = embed
        self._names: list[str] = []
        self._vecs: list[list[float]] = []

    def index(self, catalog: ToolCatalog) -> None:
        tools = list(catalog)
        self._names = [t.name for t in tools]
        vectors = self.embed([t.search_text() for t in tools]) if tools else []
        self._vecs = [_normalize(v) for v in vectors]

    def score(self, query: str) -> list[tuple[str, float]]:
        if not self._names:
            raise RuntimeError("index() must be called before score()")
        q = _normalize(self.embed([query])[0])
        results = [(n, sum(a * b for a, b in zip(q, v))) for n, v in zip(self._names, self._vecs)]
        results.sort(key=lambda item: (-item[1], item[0]))
        return results


class HybridRetriever(Retriever):
    """Reciprocal rank fusion of BM25 and an embedding retriever.

    Keyword search is strong on exact terms (SKUs, product names); embeddings
    are strong on paraphrase ("money back" vs "refund"). Fusing ranks avoids
    having to calibrate their very different score scales.
    """

    def __init__(self, embed: EmbedFn, rrf_k: int = 60) -> None:
        self.bm25 = BM25Retriever()
        self.dense = EmbeddingRetriever(embed)
        self.rrf_k = rrf_k

    def index(self, catalog: ToolCatalog) -> None:
        self.bm25.index(catalog)
        self.dense.index(catalog)

    def score(self, query: str) -> list[tuple[str, float]]:
        fused: dict[str, float] = {}
        for ranking in (self.bm25.score(query), self.dense.score(query)):
            for rank, (name, _) in enumerate(ranking, start=1):
                fused[name] = fused.get(name, 0.0) + 1.0 / (self.rrf_k + rank)
        results = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
        return results
