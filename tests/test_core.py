"""Offline tests - small, hand-checked corpora; all deterministic, no network."""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bm25lite import BM25, tokens, STOPWORDS  # noqa: E402


def test_tokens_basic():
    assert tokens("Hello, WORLD! foo_bar 42") == ["hello", "world", "foo_bar", "42"]
    assert tokens("") == []
    assert tokens("!!! ??? ...") == []


def test_tokens_stopwords():
    assert tokens("the cat and the dog", stopwords=STOPWORDS) == ["cat", "dog"]
    # without stopwords, everything is kept
    assert tokens("the cat") == ["the", "cat"]


def test_relevant_doc_ranks_first():
    # The document that mentions the query term most often (and is not bloated)
    # should rank first.
    idx = BM25()
    idx.index({
        "d1": "apple banana cherry",
        "d2": "apple apple apple banana",
        "d3": "cherry date elderberry",
    })
    results = idx.search("apple")
    assert results[0][0] == "d2"            # d2 has 'apple' three times
    assert [d for d, _ in results] == ["d2", "d1"]  # d3 has no 'apple' -> excluded


def test_common_term_near_zero_idf():
    # 'shared' appears in every document -> idf ~ 0, so the rare 'unicorn'
    # dominates even though d1 repeats 'shared' four times.
    idx = BM25()
    idx.index({
        "d1": "shared shared shared shared term alpha",
        "d2": "shared term beta unicorn",
        "d3": "shared term gamma",
        "d4": "shared term delta",
    })
    results = idx.search("shared unicorn")
    assert results[0][0] == "d2"            # the doc with the rare term wins
    # and it wins decisively, not by a hair
    top_score = results[0][1]
    runner_up = results[1][1]
    assert top_score > 3 * runner_up


def test_length_normalization():
    # Two docs both contain 'lighthouse' exactly once; the short one (all signal)
    # must beat the long one padded with unrelated filler.
    short = "lighthouse"
    long = "lighthouse " + " ".join("filler%d" % i for i in range(60))
    idx = BM25()
    idx.index({"short": short, "long": long})
    results = idx.search("lighthouse")
    assert results[0][0] == "short"
    assert results[0][1] > results[1][1]


def test_only_positive_scores_returned():
    idx = BM25()
    idx.index({"d1": "apple", "d2": "banana"})
    assert [d for d, _ in idx.search("apple")] == ["d1"]  # d2 (score 0) excluded


def test_absent_term_contributes_nothing():
    idx = BM25()
    idx.index({"d1": "alpha beta", "d2": "beta gamma"})
    # 'zzz' is not in the corpus, so it must not change the ranking or scores.
    assert idx.search("beta") == idx.search("beta zzz")
    # a query made only of absent terms returns nothing
    assert idx.search("zzz qqq") == []


def test_empty_query_returns_empty():
    idx = BM25()
    idx.index({"d1": "hello world"})
    assert idx.search("") == []
    assert idx.search("    ") == []
    assert idx.search("!!! ???") == []     # tokenizes to nothing


def test_limit():
    idx = BM25()
    idx.index({str(i): "common" for i in range(5)})
    assert len(idx.search("common", limit=3)) == 3
    assert len(idx.search("common")) == 5  # default limit is 10


def test_index_accepts_pairs():
    idx = BM25()
    idx.index([("a", "x y"), ("b", "y z")])
    assert len(idx) == 2
    assert [d for d, _ in idx.search("x")] == ["a"]


def test_stopwords_in_index():
    idx = BM25(stopwords=STOPWORDS)
    idx.index({"d1": "the quick brown fox", "d2": "the lazy dog"})
    assert "the" not in idx.postings              # dropped from documents
    assert [d for d, _ in idx.search("the fox")] == ["d1"]  # dropped from query too


def test_save_load_roundtrip():
    idx = BM25(k1=1.7, b=0.6, stopwords=STOPWORDS)
    idx.index({
        "d1": "alpha beta gamma the",
        "d2": "beta beta delta",
        "d3": "gamma gamma gamma epsilon",
        "d4": "alpha epsilon zeta",
    })
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        idx.save(path)
        loaded = BM25.load(path)
        # identical search() results (ordered lists of (doc_id, score))
        for q in ["beta", "gamma", "alpha epsilon", "beta gamma the", "absent"]:
            assert idx.search(q) == loaded.search(q)
        # preserves len and parameters
        assert len(idx) == len(loaded) == 4
        assert loaded.k1 == 1.7 and loaded.b == 0.6
        assert loaded.stopwords == idx.stopwords
    finally:
        os.remove(path)


def test_docs_and_hygiene():
    from pathlib import Path
    import re

    root = Path(__file__).resolve().parents[1]
    docs = {
        name: (root / name).read_text(encoding="utf-8")
        for name in ("README.md", "SKILL.md", "llms.txt", "ATTRIBUTION_AND_PRIOR_ART.md")
    }
    for url in (
        "https://github.com/Amarel-Taylor-Scott/org-brain-generator",
        "https://amarel-taylor-scott.github.io/playgrounds/",
        "https://teleionlabs.com/grader",
        "https://teleionlabs.com/pricing",
    ):
        assert url in docs["README.md"]

    assert docs["SKILL.md"].startswith("---\nname: bm25lite\n")
    assert "[ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md)" in docs["llms.txt"]
    assert "Robertson" in docs["ATTRIBUTION_AND_PRIOR_ART.md"]

    banned_re = re.compile(
        bytes.fromhex(
            "5c6272756c65626f6f5b6b745d5b612d7a5f5d2a7c5c6272756c655b2d5f205d7061636b733f5c62"
            "7c5c62617070726f7665645c732b283f3a6974656d733f7c72756c65733f7c7265636f7264733f7c"
            "636f6e74726f6c733f7c706f6c6963283f3a797c696573297c736f75726365733f7c616e73776572"
            "733f7c66656564295c627c5c626163746976655c732b76657269666965645c732b72756c65733f5c62"
        ).decode("utf-8"),
        re.IGNORECASE,
    )
    for name, content in docs.items():
        assert "\u2014" not in content, f"em-dash in {name}"
        assert not banned_re.search(content), f"banned phrase in {name}"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("\n%d passed" % len(fns))
