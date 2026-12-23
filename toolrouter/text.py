"""Small, dependency-free text helpers shared by the retriever and linter."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")

# Words that carry little signal for telling tools apart.
STOPWORDS = frozenset(
    """a an and are as at be by for from get gets has have in into is it its of on or
    the this that to use used uses using with when which will you your can may
    returns return given""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords, light stemming."""
    tokens = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        tokens.append(stem(tok))
    return tokens


def stem(word: str) -> str:
    """A deliberately tiny suffix stripper; good enough for tool descriptions."""
    for suffix in ("ing", "ies", "es", "ed", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            if suffix == "ies":
                return word[: -len(suffix)] + "y"
            return word[: -len(suffix)]
    return word


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
