"""``bm25lite`` CLI — build and query a BM25 index from the shell.

    bm25lite index corpus.jsonl -o index.json       # build + persist an index
    bm25lite search "space probe" index.json         # query a saved index
    bm25lite search "space probe" corpus.jsonl        # build in memory, then query

Corpora are JSONL: one JSON object per line, with a text field (``--field``,
default ``text``) and an id field (``--id-field``, default ``id``; falls back to
the line number when absent).
"""

from __future__ import annotations

import argparse
import json
import sys

from .index import BM25


def _read_jsonl(path, id_field, field):
    """Read a JSONL corpus into a list of ``(doc_id, text)`` pairs."""
    docs = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                doc_id = obj.get(id_field, i)
                val = obj.get(field, "")
            else:
                doc_id, val = i, obj
            text = val if isinstance(val, str) else ("" if val is None else str(val))
            docs.append((doc_id, text))
    return docs


def _looks_like_index(data):
    return (isinstance(data, dict)
            and "postings" in data and "doc_ids" in data and "N" in data)


def _load_or_build(source, id_field, field):
    """Load ``source`` as a saved index, or build one from it as a JSONL corpus."""
    try:
        with open(source, encoding="utf-8") as f:
            data = json.load(f)
        if _looks_like_index(data):
            return BM25.from_dict(data)
    except ValueError:
        pass  # not a single JSON object -> treat it as a JSONL corpus
    return BM25().index(_read_jsonl(source, id_field, field))


def _cmd_index(a) -> int:
    idx = BM25().index(_read_jsonl(a.file, a.id_field, a.field))
    idx.save(a.output)
    sys.stderr.write("bm25lite: indexed %d docs -> %s\n" % (len(idx), a.output))
    return 0


def _cmd_search(a) -> int:
    idx = _load_or_build(a.source, a.id_field, a.field)
    for doc_id, score in idx.search(a.query, limit=a.limit):
        print("%s\t%.6f" % (doc_id, score))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="bm25lite",
        description="Build and query an Okapi BM25 lexical index (stdlib only).",
    )
    sub = p.add_subparsers(dest="cmd")

    pi = sub.add_parser("index", help="build a BM25 index from a JSONL corpus")
    pi.add_argument("file", help="input JSONL corpus (one object per line)")
    pi.add_argument("--field", default="text", help="document text field (default: text)")
    pi.add_argument("--id-field", default="id", help="document id field (default: id)")
    pi.add_argument("-o", "--output", default="idx.json",
                    help="output index path (default: idx.json)")

    ps = sub.add_parser("search", help="search a saved index or a JSONL corpus")
    ps.add_argument("query", help="query string")
    ps.add_argument("source", help="saved index (e.g. idx.json) or a JSONL corpus")
    ps.add_argument("--limit", type=int, default=10, help="max results (default: 10)")
    ps.add_argument("--field", default="text",
                    help="document text field when source is a corpus (default: text)")
    ps.add_argument("--id-field", default="id",
                    help="document id field when source is a corpus (default: id)")

    a = p.parse_args(argv)
    try:
        if a.cmd == "index":
            return _cmd_index(a)
        if a.cmd == "search":
            return _cmd_search(a)
    except (OSError, ValueError) as e:  # noqa: BLE001 — CLI boundary
        sys.stderr.write("bm25lite: %s\n" % e)
        return 1
    p.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
