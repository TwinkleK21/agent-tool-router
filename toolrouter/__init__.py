"""toolrouter: pick the right few tools for an AI agent, and measure whether you did.

An agent with hundreds of tools cannot see all of them on every call. A router
narrows the catalog to the top-k tools for each request. This package gives you
that router plus the two things that make it safe to rely on:

* a linter that catches tool descriptions a retriever cannot tell apart, and
* an eval harness that tells you whether the right tool lands in the top k.
"""

from .catalog import Tool, ToolCatalog
from .retrievers import BM25Retriever, Retriever
from .router import Router, RouteResult
from .lint import LintIssue, lint_catalog
from .evals import EvalCase, EvalReport, evaluate

__all__ = [
    "Tool",
    "ToolCatalog",
    "Retriever",
    "BM25Retriever",
    "Router",
    "RouteResult",
    "LintIssue",
    "lint_catalog",
    "EvalCase",
    "EvalReport",
    "evaluate",
]

__version__ = "0.1.0"
