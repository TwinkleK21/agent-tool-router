import json
from pathlib import Path

import pytest

from toolrouter import (
    BM25Retriever,
    EvalCase,
    Router,
    Tool,
    ToolCatalog,
    evaluate,
    lint_catalog,
)
from toolrouter.cli import main
from toolrouter.embedding import EmbeddingRetriever, HybridRetriever

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def catalog():
    return ToolCatalog([
        Tool("payments.refund", "Issue a refund to the original payment method for an order.", owner="pay"),
        Tool("orders.track", "Get carrier tracking status for a shipped package.", owner="ord"),
        Tool("orders.cancel", "Cancel an order that has not shipped yet.", owner="ord"),
        Tool("sms.send", "Send a text message to a customer's phone.", owner="msg"),
    ])


def test_duplicate_names_rejected():
    with pytest.raises(ValueError):
        ToolCatalog([Tool("a", "x y z"), Tool("a", "other")])


def test_bm25_ranks_matching_tool_first(catalog):
    r = BM25Retriever()
    r.index(catalog)
    ranked = r.score("track my package")
    assert ranked[0][0] == "orders.track"
    assert len(ranked) == len(catalog)


def test_score_before_index_raises():
    with pytest.raises(RuntimeError):
        BM25Retriever().score("anything")


def test_router_respects_k_and_min_score(catalog):
    router = Router(catalog, k=2)
    result = router.route("refund my order")
    assert len(result.tools) <= 2
    assert result.names[0] == "payments.refund"
    # a request matching nothing returns no tools instead of random ones
    assert Router(catalog, k=3).route("zzzz qqqq").tools == []


def test_always_include_is_pinned_and_not_counted(catalog):
    router = Router(catalog, k=1, always_include=["sms.send"])
    result = router.route("refund please")
    assert result.names == ["sms.send", "payments.refund"]
    with pytest.raises(KeyError):
        Router(catalog, always_include=["missing"])


def test_invalid_k():
    with pytest.raises(ValueError):
        Router(ToolCatalog([Tool("a", "b c d e f g", owner="x")]), k=0)


def test_lint_finds_problems():
    cat = ToolCatalog([
        Tool("a", "", owner="o"),
        Tool("b", "Short desc", owner="o"),
        Tool("c", "Send an email message to a customer or recipient today.", owner="o"),
        Tool("d", "Send an email message to a customer or recipient today.", owner="o"),
        Tool("e", "Look up a customer by name, email or phone number."),
    ])
    codes = {i.code for i in lint_catalog(cat)}
    assert {"empty-description", "short-description", "duplicate-description", "no-owner"} <= codes
    assert lint_catalog(cat)[0].severity == "error"


def test_evaluate_reports_recall_mrr_and_misses(catalog):
    router = Router(catalog, k=1)
    cases = [
        EvalCase("refund my order", "payments.refund"),
        EvalCase("where is my package", "orders.track"),
        EvalCase("text the customer", "sms.send"),
    ]
    report = evaluate(router, cases)
    assert report.total == 3
    assert 0.0 <= report.recall_at_k <= 1.0
    assert 0.0 < report.mrr <= 1.0
    assert report.hits + len(report.misses) == 3


def test_evaluate_rejects_unknown_expected_tool(catalog):
    with pytest.raises(KeyError):
        evaluate(Router(catalog), [EvalCase("x", "nope")])


def _bag_of_letters(texts):
    # deterministic toy embedding: letter frequencies
    vecs = []
    for t in texts:
        v = [0.0] * 26
        for ch in t.lower():
            if "a" <= ch <= "z":
                v[ord(ch) - 97] += 1
        vecs.append(v)
    return vecs


def test_embedding_and_hybrid_retrievers_rank_all_tools(catalog):
    for retriever in (EmbeddingRetriever(_bag_of_letters), HybridRetriever(_bag_of_letters)):
        router = Router(catalog, retriever=retriever, k=4)
        ranked = retriever.score("refund order")
        assert {n for n, _ in ranked} == {t.name for t in catalog}
        assert len(router.route("refund order").tools) >= 1


def test_example_catalog_is_clean_and_meets_baseline():
    cat = ToolCatalog.from_json(EXAMPLES / "catalog.json")
    assert not [i for i in lint_catalog(cat) if i.severity == "error"]
    rc = main(["eval", str(EXAMPLES / "catalog_improved.json"),
               str(EXAMPLES / "eval_cases.jsonl"), "--min-recall", "0.9"])
    assert rc == 0


def test_cli_min_recall_gate_fails(tmp_path):
    cat = tmp_path / "c.json"
    cat.write_text(json.dumps([
        {"name": "a", "description": "alpha tool for alpha things", "owner": "x"},
        {"name": "b", "description": "beta tool for beta things", "owner": "x"},
    ]))
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps({"query": "alpha", "expected": "b"}) + "\n")
    assert main(["eval", str(cat), str(cases), "-k", "1", "--min-recall", "1.0"]) == 1
