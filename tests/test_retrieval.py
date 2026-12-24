import math

import pytest

from docintel.bm25 import BM25, s_stem, tokenize
from docintel.chunking import chunk_sections
from docintel.fusion import rrf
from docintel.parsing import Section, _parse_markdown


def test_tokenize_drops_stopwords_and_case():
    assert tokenize("What is the Refund window?") == ["refund", "window"]


def test_s_stemmer_folds_plurals_only():
    assert [s_stem(w) for w in ["hotels", "policies", "classes", "status", "glass", "bus"]] == [
        "hotel", "policy", "classe", "status", "glass", "bus"]


def test_bm25_prefers_rarer_matching_term():
    docs = ["refund policy for orders", "orders ship in two days", "orders orders orders"]
    bm25 = BM25().fit(docs)
    top = bm25.top_k("refund orders", 3)
    assert top[0][0] == 0
    assert bm25.idf("refund") > bm25.idf("orders")


def test_bm25_unknown_terms_score_nothing():
    bm25 = BM25().fit(["alpha beta", "gamma"])
    assert bm25.top_k("zeta", 5) == []


def test_rrf_matches_formula_and_rewards_agreement():
    fused = dict(rrf([["a", "b", "c"], ["b", "a", "d"]], k=60))
    assert math.isclose(fused["a"], 1 / 61 + 1 / 62)
    assert math.isclose(fused["d"], 1 / 63)
    order = [item for item, _ in rrf([["x", "y"], ["y", "z"]], k=60)]
    assert order[0] == "y"


def test_rrf_rejects_bad_weights():
    with pytest.raises(ValueError):
        rrf([["a"]], weights=[1.0, 2.0])


def test_chunking_overlaps_and_keeps_page():
    text = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_sections([Section(text, page=3)], max_words=10, overlap=2)
    assert [c.text.split()[0] for c in chunks] == ["w0", "w8", "w16"]
    assert chunks[-1].text.split()[-1] == "w24"
    assert all(c.page == 3 for c in chunks)


def test_chunking_never_crosses_sections():
    sections = [Section("a b c", page=1), Section("d e f", page=2)]
    chunks = chunk_sections(sections, max_words=10, overlap=0)
    assert [(c.text, c.page) for c in chunks] == [("a b c", 1), ("d e f", 2)]


def test_chunking_validates_arguments():
    with pytest.raises(ValueError):
        chunk_sections([Section("x")], max_words=5, overlap=5)


def test_markdown_sections_follow_headings_but_not_code():
    md = "# Leave\nTwelve days.\n```\n# not a heading\n```\n## Sick leave\nSix days."
    sections = _parse_markdown(md)
    assert [s.heading for s in sections] == ["Leave", "Sick leave"]
    assert "# not a heading" in sections[0].text
