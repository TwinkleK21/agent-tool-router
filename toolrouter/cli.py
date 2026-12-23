"""Command line: ``toolrouter lint``, ``toolrouter route``, ``toolrouter eval``."""

from __future__ import annotations

import argparse
import json
import sys

from .catalog import ToolCatalog
from .evals import evaluate, load_cases
from .lint import lint_catalog
from .router import Router


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="toolrouter", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_lint = sub.add_parser("lint", help="find tool descriptions that hurt retrieval")
    p_lint.add_argument("catalog")

    p_route = sub.add_parser("route", help="show the top-k tools for a request")
    p_route.add_argument("catalog")
    p_route.add_argument("query")
    p_route.add_argument("-k", type=int, default=5)

    p_eval = sub.add_parser("eval", help="measure recall@k on labeled requests")
    p_eval.add_argument("catalog")
    p_eval.add_argument("cases", help="JSONL file of {query, expected}")
    p_eval.add_argument("-k", type=int, default=5)
    p_eval.add_argument("--json", action="store_true", help="print the report as JSON")
    p_eval.add_argument("--min-recall", type=float, default=None,
                        help="exit non-zero if recall@k is below this (for CI)")

    args = parser.parse_args(argv)
    catalog = ToolCatalog.from_json(args.catalog)

    if args.cmd == "lint":
        issues = lint_catalog(catalog)
        for issue in issues:
            print(issue)
        errors = sum(1 for i in issues if i.severity == "error")
        print(f"{len(catalog)} tools, {errors} errors, {len(issues) - errors} warnings")
        return 1 if errors else 0

    router = Router(catalog, k=args.k)

    if args.cmd == "route":
        result = router.route(args.query)
        for tool in result.tools:
            print(f"{result.scores[tool.name]:7.3f}  {tool.name}")
        return 0

    report = evaluate(router, load_cases(args.cases))
    print(json.dumps(report.to_dict(), indent=2) if args.json else report.summary())
    if args.min_recall is not None and report.recall_at_k < args.min_recall:
        print(f"recall@{args.k} {report.recall_at_k:.1%} is below {args.min_recall:.1%}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
