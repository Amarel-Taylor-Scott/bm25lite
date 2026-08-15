"""UNG node adapters for bm25lite — pure, JSON-in/JSON-out wrappers.

Each function wraps a documented bm25lite API with JSON-serializable inputs
and outputs only (dict/list/str/int/float/bool/None). The stateful ``BM25``
class becomes a build/apply pair: ``build-index`` returns the JSON snapshot
from ``BM25.to_dict()`` and ``search`` rebuilds via ``BM25.from_dict`` — the
persistence round-trip the library guarantees byte-for-byte. ``save``/``load``
(file I/O) are intentionally not wrapped; the index state flows as data.
No I/O, no network, no filesystem access.
"""

from __future__ import annotations

from .index import BM25
from .tokenize import STOPWORDS, tokens as _tokens


def build_index(docs: dict, k1: float = 1.5, b: float = 0.75,
                use_stopwords: bool = False) -> dict:
    """Build a BM25 index over {doc_id: text} and return its JSON snapshot."""
    stop = STOPWORDS if use_stopwords else None
    return BM25(k1=k1, b=b, stopwords=stop).index(docs).to_dict()


def search_index(index: dict, query: str, limit: int = 10) -> list:
    """Search a build-index snapshot; return [doc_id, score] pairs, best first."""
    return [[doc_id, score]
            for doc_id, score in BM25.from_dict(index).search(query, limit=limit)]


def search_corpus(docs: dict, query: str, k1: float = 1.5, b: float = 0.75,
                  use_stopwords: bool = False, limit: int = 10) -> list:
    """Index {doc_id: text} in memory and search it in one step."""
    stop = STOPWORDS if use_stopwords else None
    idx = BM25(k1=k1, b=b, stopwords=stop).index(docs)
    return [[doc_id, score] for doc_id, score in idx.search(query, limit=limit)]


def tokenize_text(text: str, use_stopwords: bool = False) -> list:
    """Lowercase and split text on non-alphanumeric runs (optional stopwords)."""
    stop = STOPWORDS if use_stopwords else None
    return _tokens(text, stopwords=stop)


_TAGS = ["license.mit", "runtime.python", "dependency-free"]

_OKAPI_PARAMS = [
    {"name": "k1", "value_type": "number", "default": 1.5, "required": False},
    {"name": "b", "value_type": "number", "default": 0.75, "required": False},
    {"name": "use_stopwords", "value_type": "boolean", "default": False,
     "required": False, "choices": [True, False]},
]

_DOCS_IN = [{"name": "docs", "type_id": "amarel.types.files",
             "description": "{doc_id: text} corpus to index."}]


def _node(fn, action, caps, summary, inputs, outputs, parameters):
    return {
        "fn": fn,
        "id": "amarel.bm25lite." + action,
        "capabilities": caps,
        "summary": summary,
        "inputs": inputs,
        "outputs": outputs,
        "parameters": parameters,
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": _TAGS,
    }


NODES = [
    _node(build_index, "build-index", ["search.build-index"],
          "Build an Okapi BM25 inverted index over a {doc_id: text} corpus "
          "and return its portable JSON snapshot.",
          _DOCS_IN,
          [{"name": "index", "type_id": "amarel.types.index-state",
            "description": "BM25.to_dict() snapshot (postings, df, lengths, params)."}],
          _OKAPI_PARAMS),
    _node(search_index, "search", ["search.rank"],
          "Search a BM25 index snapshot; scores are identical to the index "
          "that produced the snapshot.",
          [{"name": "index", "type_id": "amarel.types.index-state",
            "description": "A snapshot produced by the build-index node."},
           {"name": "query", "type_id": "amarel.types.text",
            "description": "The search query."}],
          [{"name": "ranking", "type_id": "amarel.types.rankings",
            "description": "[doc_id, score] pairs, best first, positive scores only."}],
          [{"name": "limit", "value_type": "integer", "default": 10,
            "required": False}]),
    _node(search_corpus, "search-corpus", ["search.rank"],
          "Index a {doc_id: text} corpus in memory and rank it against a "
          "query in one step.",
          _DOCS_IN + [{"name": "query", "type_id": "amarel.types.text",
                       "description": "The search query."}],
          [{"name": "ranking", "type_id": "amarel.types.rankings",
            "description": "[doc_id, score] pairs, best first, positive scores only."}],
          _OKAPI_PARAMS + [{"name": "limit", "value_type": "integer",
                            "default": 10, "required": False}]),
    _node(tokenize_text, "tokenize", ["text.tokenize"],
          "Lowercase and split text on non-alphanumeric runs (keeping _), "
          "optionally dropping the built-in stopword list.",
          [{"name": "text", "type_id": "amarel.types.text",
            "description": "The text to tokenize."}],
          [{"name": "tokens", "type_id": "amarel.types.text-list",
            "description": "The token strings, in order."}],
          [{"name": "use_stopwords", "value_type": "boolean", "default": False,
            "required": False, "choices": [True, False]}]),
]
