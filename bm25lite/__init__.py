"""bm25lite — a small, persistable Okapi BM25 lexical search index (stdlib only).

Add keyword/lexical retrieval to a RAG pipeline without ``rank_bm25`` or a search
server. Build an index, search it, and round-trip it to JSON for identical
results on reload.

    from bm25lite import BM25

    idx = BM25()
    idx.index({"a": "the cat sat on the mat", "b": "dogs and cats are friends"})
    idx.search("cat")            # [('a', ...)]
"""

from __future__ import annotations

from .index import BM25
from .tokenize import tokens, STOPWORDS

__all__ = ["BM25", "tokens", "STOPWORDS"]
__version__ = "0.1.0"
