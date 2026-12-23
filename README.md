# agent-tool-router

**Your agent has 500 tools. It can only see five.** This library picks the right five, and tells you when it didn't.

When an agent is connected to many MCP servers, sending every tool definition on every call wastes context and makes the model pick worse. The usual fix is a retrieval step that hands the model only the top-k tools for each request. That moves the failure from "the model couldn't see the tool" to "the retriever didn't surface the tool", which is only better if you measure it.

`agent-tool-router` gives you three things:

| Piece | What it does |
|---|---|
| **Router** | Ranks the catalog for each request and returns the top-k tools, plus any tools you pin on every call. Drops zero-score tools so vague requests get fewer tools, not random ones. |
| **Linter** | Flags tool descriptions a retriever cannot use: empty, too short, duplicated, overlapping, or with no owner. |
| **Eval harness** | Runs labeled requests through the router and reports recall@k, MRR, and every miss with the rank the right tool actually got. A `--min-recall` flag turns it into a CI gate. |

Core has **no dependencies** (BM25 in pure Python). Bring your own embedding model for paraphrase-heavy traffic with `EmbeddingRetriever` or `HybridRetriever`.

Background: [Your Agent Has 500 Tools: It Can Only See Five](https://hackernoon.com/your-agent-has-500-tools-it-can-only-see-five) (HackerNoon).

## Quick start

```bash
pip install -e ".[dev]"

toolrouter lint  examples/catalog.json
toolrouter route examples/catalog_improved.json "I want my money back for order 5512" -k 5
toolrouter eval  examples/catalog.json examples/eval_cases.jsonl -k 5
```

```python
from toolrouter import Router, ToolCatalog

catalog = ToolCatalog.from_json("examples/catalog.json")
router = Router(catalog, k=5, always_include=["kb.search_articles"])
result = router.route("where is my package?")
tools_for_the_model = result.tools  # send only these schemas to the LLM
```

## Results on the example catalog

The repo ships a 40-tool customer-commerce catalog, 48 labeled requests, and 15 **held-out** requests that were never used to tune anything. All numbers below are from the included BM25 retriever with k = 5, and you can reproduce them with the commands above.

| Catalog | Tuning set recall@5 | Held-out recall@5 | Held-out MRR |
|---|---|---|---|
| `catalog.json` (original descriptions) | 85.4% (41/48) | 53.3% (8/15) | 0.592 |
| `catalog_improved.json` (6 descriptions rewritten) | 100% (48/48) | 66.7% (10/15) | 0.707 |

What this shows:

1. **Descriptions matter most.** Rewriting six descriptions in the user's own words ("money back", "text message", "openings") fixed every miss in the tuning set, with no change to the retriever.
2. **Tuning-set scores lie.** The improved catalog hit 100% on the cases it was tuned on but 67% on new phrasings. Always keep a held-out set.
3. **Keyword search has a ceiling on paraphrase.** The remaining held-out misses are paraphrases with no shared words. That is the point where `HybridRetriever` with an embedding model earns its cost.

## Recommended workflow

1. **Count and dedupe.** Run `toolrouter lint` and fix every error before adding retrieval.
2. **Label real traffic.** Write 50+ `{query, expected}` pairs from real requests. Hold back a third.
3. **Measure the baseline** with `toolrouter eval`.
4. **Rewrite descriptions** for the misses, in your users' words. Re-measure on the held-out set.
5. **Add embeddings** only if held-out recall is still too low.
6. **Gate CI** with `--min-recall` so a new tool with a vague description can't silently break routing.

## Using embeddings

```python
from sentence_transformers import SentenceTransformer
from toolrouter import Router, ToolCatalog
from toolrouter.embedding import HybridRetriever

model = SentenceTransformer("all-MiniLM-L6-v2")
retriever = HybridRetriever(lambda texts: model.encode(list(texts)).tolist())
router = Router(ToolCatalog.from_json("examples/catalog.json"), retriever=retriever, k=5)
```

`HybridRetriever` fuses BM25 and embedding rankings with reciprocal rank fusion, so you don't have to calibrate two different score scales. Any function from `list[str]` to vectors works, whether it's a local model, Ollama, or a hosted embeddings API.

## Design notes

- **Deterministic ties.** Equal scores are broken by tool name, so evals are reproducible.
- **Pinned tools don't count against k.** Use `always_include` for a `search_tools` fallback or the few tools used on most requests.
- **Evals use the full ranking.** A miss reports where the right tool actually ranked, which tells you whether to raise k or fix the description.

## Development

```bash
pytest -q
```

CI runs the tests on Python 3.10–3.12 and fails if recall@5 on the example set drops below 90%.

## License

MIT
