"""Okapi BM25 — a small, persistable lexical search index (stdlib only).

``BM25`` builds an inverted index from a corpus, ranks queries with the standard
Okapi BM25 formula, and round-trips to JSON so an index can be built once and
reloaded for identical search results. No ``rank_bm25``, no search server — just
:mod:`math`, :mod:`json`, and :mod:`re`.
"""

from __future__ import annotations

import json
import math

from .tokenize import tokens


class BM25:
    """An Okapi BM25 lexical search index.

    Args:
        k1: Term-frequency saturation (typical 1.2-2.0; default ``1.5``).
        b: Length-normalization strength in ``[0, 1]`` (default ``0.75``).
        stopwords: Optional iterable of terms dropped at tokenization time,
            applied to both documents and queries.
    """

    def __init__(self, *, k1: float = 1.5, b: float = 0.75, stopwords=None):
        self.k1 = float(k1)
        self.b = float(b)
        self.stopwords = frozenset(stopwords) if stopwords else None
        self.doc_ids: list = []                         # position -> external doc id
        self.doc_len: list[int] = []                    # position -> document length
        self.df: dict[str, int] = {}                    # term -> document frequency
        self.postings: dict[str, dict[int, int]] = {}   # term -> {position: term freq}
        self.N: int = 0                                 # number of documents
        self.total_len: int = 0                         # sum of all document lengths

    # -- building -----------------------------------------------------------

    def add(self, doc_id, text: str) -> BM25:
        """Add a single document. ``doc_id`` should be unique within the index."""
        toks = tokens(text, stopwords=self.stopwords)
        pos = len(self.doc_ids)
        self.doc_ids.append(doc_id)
        self.doc_len.append(len(toks))
        self.N += 1
        self.total_len += len(toks)

        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        for term, freq in tf.items():
            p = self.postings.get(term)
            if p is None:
                p = self.postings[term] = {}
                self.df[term] = 0
            p[pos] = freq
            self.df[term] += 1
        return self

    def index(self, docs) -> BM25:
        """Add many documents from a ``{id: text}`` dict or ``(id, text)`` pairs."""
        items = docs.items() if isinstance(docs, dict) else docs
        for doc_id, text in items:
            self.add(doc_id, text)
        return self

    # -- querying -----------------------------------------------------------

    def search(self, query: str, limit: int = 10) -> list:
        """Return up to ``limit`` ``(doc_id, score)`` pairs, best score first.

        Scores are standard Okapi BM25 summed over the distinct query terms that
        occur in a document; only documents with a positive score are returned,
        and ties are broken by insertion order.
        """
        q = tokens(query, stopwords=self.stopwords)
        if not q or self.N == 0:
            return []
        avgdl = self.total_len / self.N
        k1, b = self.k1, self.b

        scores: dict[int, float] = {}
        for term in sorted(set(q)):
            postings = self.postings.get(term)
            if not postings:
                continue  # term absent from corpus -> contributes nothing
            df = self.df[term]
            idf = math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))
            for pos, tf in postings.items():
                dl = self.doc_len[pos]
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                scores[pos] = scores.get(pos, 0.0) + idf * (tf * (k1 + 1.0)) / denom

        ranked = [(pos, s) for pos, s in scores.items() if s > 0.0]
        ranked.sort(key=lambda ps: (-ps[1], ps[0]))  # score desc, then insertion order
        return [(self.doc_ids[pos], score) for pos, score in ranked[:limit]]

    # -- persistence --------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-serializable snapshot of the index."""
        return {
            "k1": self.k1,
            "b": self.b,
            "stopwords": sorted(self.stopwords) if self.stopwords else None,
            "doc_ids": self.doc_ids,
            "doc_len": self.doc_len,
            "df": self.df,
            "postings": {t: {str(pos): tf for pos, tf in p.items()}
                         for t, p in self.postings.items()},
            "N": self.N,
            "total_len": self.total_len,
        }

    @classmethod
    def from_dict(cls, data: dict) -> BM25:
        """Rebuild an index from :meth:`to_dict` output."""
        idx = cls(k1=data["k1"], b=data["b"], stopwords=data.get("stopwords"))
        idx.doc_ids = list(data["doc_ids"])
        idx.doc_len = [int(x) for x in data["doc_len"]]
        idx.df = {t: int(v) for t, v in data["df"].items()}
        idx.postings = {t: {int(pos): int(tf) for pos, tf in p.items()}
                        for t, p in data["postings"].items()}
        idx.N = int(data["N"])
        idx.total_len = int(data["total_len"])
        return idx

    def save(self, path) -> None:
        """Persist the index to ``path`` as JSON."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path) -> BM25:
        """Load an index previously written by :meth:`save`."""
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def __len__(self) -> int:
        return self.N

    def __repr__(self) -> str:
        return "BM25(N=%d, terms=%d, k1=%s, b=%s)" % (
            self.N, len(self.postings), self.k1, self.b)
