# Attribution and Prior Art

`bm25lite` is a clean-room, zero-dependency Python standard-library implementation released under the [MIT License](LICENSE). No third-party source code is copied or vendored.

## Foundational Algorithms and Literature

1. **Inverse Document Frequency (IDF):**
   Karen Sparck Jones, *"A statistical interpretation of term specificity and its application in retrieval"*, *Journal of Documentation*, 28(1), 11-21 (1972).
2. **Okapi BM25 Probabilistic Retrieval Model:**
   Stephen E. Robertson, Steve Walker, Susan Jones, Micheline Hancock-Beaulieu, and Mike Gatford, *"Okapi at TREC-3"*, *Proceedings of the Third Text REtrieval Conference (TREC-3)*, NIST Special Publication 500-225, 109-126 (1995).
3. **Probabilistic Relevance Framework Synthesis:**
   Stephen Robertson and Hugo Zaragoza, *"The Probabilistic Relevance Framework: BM25 and Beyond"*, *Foundations and Trends in Information Retrieval*, 3(4), 333-389 (2009).
4. **Non-Negative BM25+ / Lucene IDF Formulation:**
   `bm25lite` uses the non-negative `ln(1 + (N - df + 0.5) / (df + 0.5))` inverse document frequency formulation popularized by Apache Lucene so high-frequency terms present across most of a small corpus never produce negative term weights.

## Clean-Room Implementation Scope

All tokenization (`bm25lite/tokenize.py`), inverted-index construction and JSON serialization (`bm25lite/index.py`), CLI entry points (`bm25lite/cli.py`), and deterministic verification tests (`tests/`) were authored from scratch in pure Python standard library (`math`, `json`, `re`, `argparse`).
