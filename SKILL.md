---
name: bm25lite
description: Pure-stdlib, JSON-persistable Okapi BM25 lexical search index and CLI for deterministic keyword retrieval and hybrid RAG signal scoring.
---

# bm25lite

Build, query, persist, and reload deterministic Okapi BM25 lexical indexes in pure Python standard library (`math`, `json`, `re`) with zero external dependencies or background servers.

## Python & CLI Quickstart

```python
from bm25lite import BM25, STOPWORDS

idx = BM25(k1=1.5, b=0.75, stopwords=STOPWORDS)
idx.index({"doc_a": "rollback procedure for database migration", "doc_b": "quarterly travel reimbursement"})
hits = idx.search("database rollback", limit=5)

idx.save("/tmp/bm25_index.json")
reloaded = BM25.load("/tmp/bm25_index.json")
```

```bash
bm25lite index corpus.jsonl -o index.json
bm25lite search "database rollback" index.json --limit 5
```

## Continuous 0-100 Analog Signal Calibration

- Raw Okapi BM25 scores are unbounded non-negative lexical relevance weights (`[0, +inf)`).
- Before combining BM25 hits with dense retrievers or feeding downstream epistemic memory nodes, map raw BM25 scores onto continuous `0-100` Analog Signal Strength or fuse rank positions via Reciprocal Rank Fusion (`rrfuse`) rather than applying brittle binary cutoff gates.
- Saturation mapping such as `round(100.0 * score / (score + k_calib), 1)` or min-max query-window normalization preserves continuous `0-100` Confidence, Signal Strength, and Epistemic Contention resolution across multi-source retrieval.

## Guardrails

- Keep runtime strictly zero-dependency Python standard library with deterministic tie-breaking by insertion order.
- Verify index round-trip parity (`BM25.load(path).search(q) == idx.search(q)`) whenever modifying `bm25lite/index.py` or `bm25lite/tokenize.py`.
