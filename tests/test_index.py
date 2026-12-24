import json

import docx
import pytest

from docintel.cli import main
from docintel.index import DocIndex, IndexNotFound


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave_policy.md").write_text(
        "# Annual leave\nEmployees get 24 days of paid annual leave per calendar year.\n"
        "# Sick leave\nUp to 10 days of sick leave with a medical certificate.\n"
    )
    (docs / "travel.txt").write_text("Economy class is booked for flights under six hours. Hotels up to 150 EUR.")
    document = docx.Document()
    document.add_heading("Expense claims", level=1)
    document.add_paragraph("Claims must be filed within 30 days with original receipts.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Item", "Limit"
    table.cell(1, 0).text, table.cell(1, 1).text = "Meals", "40 EUR per day"
    document.save(docs / "expenses.docx")
    hidden = docs / ".cache"
    hidden.mkdir()
    (hidden / "secret.md").write_text("should never be indexed")
    return docs


def build(tmp_path, docs):
    index = DocIndex(tmp_path / ".docintel")
    return index, index.build([docs], dense=False)


def test_build_and_search_with_citations(tmp_path, corpus):
    index, stats = build(tmp_path, corpus)
    assert stats["files"] == 3 and stats["added"] == 3 and not stats["dense"]
    hits = index.search("how many sick days", k=2, rerank=False)
    assert hits[0].file == "docs/leave_policy.md"
    assert hits[0].heading == "Sick leave"
    assert hits[0].citation == "docs/leave_policy.md, § Sick leave"
    assert "BM25 only" in index.notes[0]


def test_docx_tables_are_searchable(tmp_path, corpus):
    index, _ = build(tmp_path, corpus)
    hits = index.search("meals limit", k=1, rerank=False)
    assert hits[0].file == "docs/expenses.docx" and "40 EUR" in hits[0].text


def test_hidden_folders_skipped(tmp_path, corpus):
    index, _ = build(tmp_path, corpus)
    assert all(".cache" not in name for name in index.files)


def test_incremental_rebuild(tmp_path, corpus):
    index, _ = build(tmp_path, corpus)
    (corpus / "travel.txt").write_text("Business class is allowed for flights over eight hours.")
    (corpus / "expenses.docx").unlink()
    stats = DocIndex(tmp_path / ".docintel").build([corpus], dense=False)
    assert (stats["unchanged"], stats["updated"], stats["removed"]) == (1, 1, 1)
    reloaded = DocIndex.load(tmp_path / ".docintel")
    assert reloaded.search("business class", k=1, rerank=False)[0].file == "docs/travel.txt"


def test_file_glob_filter_and_multi_query(tmp_path, corpus):
    index, _ = build(tmp_path, corpus)
    hits = index.search("days", k=5, rerank=False, file_glob="*.docx")
    assert {h.file for h in hits} == {"docs/expenses.docx"}
    hits = index.search("vacation entitlement", k=1, rerank=False, extra_queries=["annual leave days"])
    assert hits[0].heading == "Annual leave"


def test_neighbors_stay_in_file(tmp_path, corpus):
    index, _ = build(tmp_path, corpus)
    first = index.search("annual leave", k=1, rerank=False)[0]
    assert {c["file"] for c in index.neighbors(first.chunk_id, window=5)} == {first.file}


def test_dense_mode_without_embeddings_errors(tmp_path, corpus):
    index, _ = build(tmp_path, corpus)
    with pytest.raises(RuntimeError):
        index.search("x", mode="dense")


def test_load_missing_index(tmp_path):
    with pytest.raises(IndexNotFound):
        DocIndex.load(tmp_path / "nope")


def test_cli_end_to_end(tmp_path, corpus, capsys):
    assert main(["index", str(corpus), "--no-dense"]) == 0
    assert "Indexed 3 files" in capsys.readouterr().out
    assert main(["search", "hotel cost", "--json", "--no-rerank", "-k", "1"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["hits"][0]["file"] == "docs/travel.txt"
    chunk_id = payload["hits"][0]["chunk_id"]
    assert main(["show", str(chunk_id)]) == 0
    assert "Economy class" in capsys.readouterr().out
    assert main(["stats"]) == 0
    assert main(["--index-dir", "missing", "stats"]) == 1
