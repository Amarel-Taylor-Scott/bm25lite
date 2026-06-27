"""Tokenization for bm25lite — lowercase, split on non-alphanumeric, drop stopwords.

The tokenizer is deliberately tiny and dependency-free: it lowercases, splits on
any run of characters that is not alphanumeric or ``_``, and (optionally) drops a
small set of English stopwords. The same tokenizer is applied to documents and to
queries, so they always match.
"""

from __future__ import annotations

import re

# Split on any run of non-word characters. ``\w`` is alphanumeric + ``_``, so
# underscores are kept inside tokens while everything else separates them.
_SPLIT_RE = re.compile(r"\W+", re.UNICODE)

# A small, conservative English stopword list. Off by default — pass
# ``stopwords=STOPWORDS`` (or your own iterable) to ``tokens`` / ``BM25``.
STOPWORDS = frozenset({
    "a", "about", "again", "all", "an", "and", "any", "are", "as", "at", "be",
    "been", "being", "both", "but", "by", "can", "could", "did", "do", "does",
    "each", "few", "for", "from", "had", "has", "have", "he", "her", "him",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "may", "might",
    "more", "most", "must", "no", "not", "of", "on", "or", "other", "our",
    "over", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "then", "there", "these", "they", "this", "to", "too", "under",
    "us", "very", "was", "we", "were", "what", "when", "where", "which", "who",
    "whom", "why", "will", "with", "would", "you", "your",
})


def tokens(text: str, *, stopwords=None) -> list[str]:
    """Tokenize ``text`` into a list of lowercase terms.

    Lowercases, then splits on any run of characters other than letters, digits,
    or ``_``. If ``stopwords`` is given (any iterable of terms), those are dropped.
    """
    if not text:
        return []
    parts = _SPLIT_RE.split(text.lower())
    if stopwords:
        sw = stopwords if isinstance(stopwords, (set, frozenset)) else set(stopwords)
        return [t for t in parts if t and t not in sw]
    return [t for t in parts if t]
