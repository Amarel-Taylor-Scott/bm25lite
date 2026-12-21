# bm25lite

> A small, **persistable** Okapi BM25 lexical search index - the keyword
> retrieval you reach for to add search to a RAG pipeline. **Stdlib only**: no
> `rank_bm25`, no Elasticsearch, just `math`, `json`, and `re`.

```python
from bm25lite import BM25

idx = BM25()
idx.index({
    "doc1": "the cat sat on the mat",
    "doc2": "the cat chased the cat up the tree",
    "doc3": "a quick brown fox",
})

idx.search("cat")
# [('doc2', 0.606...), ('doc1', 0.470...)]   # doc2 mentions "cat" twice

idx.save("index.json")
BM25.load("index.json").search("cat")        # identical results, no re-indexing
```

No dependencies. No network. No model call. Build once, persist to JSON, reload
anywhere - a loaded index scores byte-for-byte the same as the one you saved.

## Why

Dense/vector retrieval misses exact keywords - names, error codes, rare terms -
so BM25 is the lexical half of every serious RAG stack. The usual options are a
heavy search server or `rank_bm25`, which holds the index in memory and **can't
save it**: you re-tokenize the whole corpus on every process start. `bm25lite` is
one small class that builds, scores, **and persists**.

## API

```python
from bm25lite import BM25, tokens, STOPWORDS

idx = BM25(k1=1.5, b=0.75, stopwords=None)   # tunable Okapi params
idx.add(doc_id, text)                        # one document (doc_id can be any value)
idx.index({id: text, ...})                   # a dict, or an iterable of (id, text)
idx.search(query, limit=10)                  # -> [(doc_id, score), ...] best first
len(idx)                                     # number of documents

idx.save("index.json")                       # JSON round-trip ...
idx = BM25.load("index.json")                # ... preserving k1/b, postings, df, N

tokens("Hello, WORLD!")                      # ['hello', 'world']
tokens("the cat", stopwords=STOPWORDS)       # ['cat']
```

`search` returns only documents with a positive score, highest first, with ties
broken by insertion order. `stopwords` (any iterable, e.g. the built-in
`STOPWORDS`) is applied to both documents and queries and is saved with the index.

## Scoring

Standard Okapi BM25. For each distinct query term *t* present in document *d*:

```
idf(t)  =  ln(1 + (N - df + 0.5) / (df + 0.5))
score  +=  idf(t) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl/avgdl))
```

where `df` is the number of documents containing *t*, `tf` its frequency in *d*,
`dl` the document's length, `avgdl` the mean length, and `N` the corpus size. The
`1 +` inside the idf keeps it non-negative, so a term in *every* document
contributes ~0 and a rare term dominates the ranking. `k1` tunes term-frequency
saturation; `b` tunes length normalization (`0` = none, `1` = full).

## CLI

```bash
# build an index from a JSONL corpus (one {"id": ..., "text": ...} per line)
bm25lite index corpus.jsonl -o index.json

# search a saved index ...
bm25lite search "space probe" index.json --limit 5

# ... or search a JSONL corpus directly (built in memory, nothing written)
bm25lite search "space probe" corpus.jsonl --field body --id-field slug
```

Output is `doc_id<TAB>score`, one result per line. `--field` / `--id-field`
choose which JSON keys hold the text and id (defaults `text` / `id`; the id falls
back to the line number). `search` auto-detects whether its source is a saved
index or a raw corpus.

## Layout

```
bm25lite/
  tokenize.py   lowercase, split on non-alphanumeric (keeps _), optional stopwords
  index.py      the BM25 class: add / index / search / save / load
  cli.py        the `bm25lite` command (index, search)
```

MIT. Stdlib only - no dependencies, no network, no API keys.

See [ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md) for foundational information-retrieval references and clean-room implementation notes.

## Related Open-Core & Hosted Ecosystem

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator) - MIT pure-stdlib composable Analog `0-100` Epistemic Org Brain generator with `37+` CLI subcommands, bidirectional Markdown/Obsidian vault sync, and zero-dependency STDIO + HTTP `/mcp/v1` MCP server.
- [Interactive Playgrounds](https://amarel-taylor-scott.github.io/playgrounds/) - Browser-based Analog `0-100` Confidence, Signal Strength, and Contention playgrounds.
- [Teleion Labs Policy Contradiction Grader](https://teleionlabs.com/grader) - Evaluate organizational policy contention and continuous `0-100` epistemic grounding.
- [Teleion Labs Hosted Plans & Pricing](https://teleionlabs.com/pricing) - Managed Analog Org Brain and Policy Contradiction Shield tiers.
