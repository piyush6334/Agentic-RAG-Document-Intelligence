# docintel: hybrid document retrieval for AI agents

[![tests](https://github.com/piyush6334/Agentic-RAG-Document-Intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/piyush6334/Agentic-RAG-Document-Intelligence/actions/workflows/ci.yml)

Ask questions over your own PDFs, Word files and notes and get **page-level citations**, using
local retrieval: BM25 + dense embeddings, fused with Reciprocal Rank Fusion, then reranked by
a cross-encoder. It runs on a laptop CPU with no API keys or vector database, and documents
never leave the machine.

It is designed to be driven by an AI agent (Claude Code, Codex, Cursor ...): the agent plans
several phrasings of a question, `docintel` retrieves and fuses them, and the agent reads the
cited passages and writes the answer. It works just as well as a CLI or a Python library.

```text
$ docintel index ./policies
Indexed 2 files, 4 chunks (added 2, updated 0, unchanged 0, removed 0); retrieval: hybrid

$ docintel search "WFH rules" -q "remote work from home policy" -k 1
[1] policies/hr.md, § Remote work  (id 0, score 0.001; bm25 #1, dense #1)
    Staff may work from home two days a week with manager approval.
```

> **Ready-made agent skill:** want this as a drop-in skill for Claude Code, Codex or Cursor
> (one self-contained script plus a SKILL.md workflow that plans searches and cites pages)?
> It is on Agensi: [Doc Intel: Cited Answers from Your PDFs & Docs](https://agensi.io/skills/doc-intel-cited-answers-from-your-pdfs-docs).
> This repo, the engine underneath, stays free and MIT.

## Benchmark

BEIR **SciFact** test split: 5,183 research abstracts, 300 questions, measured 2026-12-24 on
an Apple M2 laptop CPU (`eval/run_beir.py`, fused pool of 100 candidates).

| Retrieval | nDCG@10 | Recall@10 | Recall@100 | MRR@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.673 | 0.800 | 0.899 | 0.640 |
| Dense (bge-small-en-v1.5) | 0.706 | 0.830 | 0.943 | 0.672 |
| **Hybrid: BM25 + dense, RRF** | **0.714** | **0.833** | **0.965** | **0.683** |
| Hybrid + cross-encoder rerank | 0.671 | 0.806 | 0.965 | 0.635 |

What the numbers say:

- **Hybrid beats either retriever alone** on every metric, and finds a relevant abstract in
  the top 100 for 96.5% of questions (BM25 alone: 89.9%). For reference, the BEIR paper
  reports BM25 nDCG@10 = 0.665 on SciFact, in line with this BM25 (0.673).
- **The reranker hurt on this dataset** (0.714 → 0.671). `ms-marco-MiniLM-L-6-v2` was
  trained on web-search questions, and SciFact pairs scientific claims with abstracts.
  It also costs seconds per query on a CPU, against about 13 ms for hybrid search (timings
  were taken while the laptop ran other jobs, so treat them as rough). Use `--no-rerank` for
  corpora like this. Whether reranking helps on policy- and contract-style questions is not
  measured yet; that is the next evaluation.

Reproduce with `python eval/run_beir.py` (downloads the dataset once). Raw numbers are in
[`eval/results_scifact.json`](eval/results_scifact.json).

## How it works

```mermaid
flowchart LR
    A[PDF / DOCX / MD / TXT] --> B[Parse: pages, headings, tables]
    B --> C[Chunk: 200 words, 40 overlap,<br/>never across pages or headings]
    C --> D[BM25 inverted index]
    C --> E[bge-small-en-v1.5 embeddings]
    Q[Query + agent's<br/>extra phrasings] --> D & E
    D --> F[Reciprocal Rank Fusion]
    E --> F
    F --> G[Cross-encoder rerank<br/>ms-marco-MiniLM-L-6-v2<br/>best score over phrasings]
    G --> H[Top-k hits with citations]
```

| Step | Choice | Why |
|---|---|---|
| Parsing | `pypdf` per page, `python-docx` with headings and tables, Markdown by heading | Page numbers and section names become citations |
| Chunking | 200-word windows, 40-word overlap, never crossing a page or heading | Citations stay exact; overlap keeps sentences whole at boundaries |
| Sparse | Okapi BM25 (k1 = 1.2, b = 0.75), own implementation, S-stemmer for plurals; file name and heading indexed with the text | Exact terms, codes, names and numbers |
| Dense | `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU), with BGE's query instruction | Paraphrases and synonyms |
| Fusion | RRF, k = 60, over every (phrasing × retriever) list | Rank-based, so no score calibration between BM25 and cosine is needed |
| Rerank | `ms-marco-MiniLM-L-6-v2` cross-encoder on the fused top 50, scored against every phrasing, max kept, sigmoid to 0–1 | An agent's paraphrase can rescue a passage the user's wording misses |
| Index | `chunks.jsonl` + `embeddings.npy` + `manifest.json` with SHA-256 per file | Re-indexing re-parses and re-embeds only changed files |

Without the optional `fastembed` package everything still works in BM25 mode.

## Install

```bash
pip install "docintel[models] @ git+https://github.com/piyush6334/Agentic-RAG-Document-Intelligence"
# BM25 only, no model download:
pip install "git+https://github.com/piyush6334/Agentic-RAG-Document-Intelligence"
```

Python 3.9+. The first hybrid run downloads two small ONNX models (about 150 MB) to the
fastembed cache.

## CLI

```bash
docintel index ./docs ./contracts/msa.pdf      # re-run any time; only changed files are redone
docintel search "termination notice" -q "resignation notice period" -k 5
docintel search "late fee" --file "invoices/*" --json   # filter by path glob, JSON for agents
docintel show 42 --window 1                    # a hit plus its neighbouring chunks
docintel stats
```

Options: `--mode hybrid|bm25|dense`, `--no-rerank`, `--candidates N`, `--full`,
`--index-dir` (default `.docintel`, or `DOCINTEL_INDEX`).

## Python

```python
from docintel import DocIndex

index = DocIndex(".docintel")
index.build(["./docs"])
for hit in index.search("data breach reporting deadline", extra_queries=["incident notification hours"]):
    print(hit.citation, round(hit.score, 3), hit.text[:80])
```

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[models,dev]"
pytest -q            # runs in BM25 mode; no model download needed
```

## Background

This is an independent, from-scratch implementation of the retrieval ideas I worked with in
production. The architecture write-up of that production system (Docflow, built at Saatirmind
Softech, 2025–26) is in [`docs/docflow-architecture.md`](docs/docflow-architecture.md). No
company code, data or prompts are used here.

The packaged agent skill built on these ideas is listed on
[Agensi](https://agensi.io/skills/doc-intel-cited-answers-from-your-pdfs-docs).

## Roadmap

- OCR for scanned PDFs
- FastAPI service mode
- Evaluate reranking on question-answer style data (policies, contracts) and try a stronger reranker
- Larger evaluation (more BEIR datasets, latency on bigger corpora)

## License

MIT. **Piyush Kumar** · [LinkedIn](https://www.linkedin.com/in/piyush-kumar-iiita/) ·
[Portfolio](https://github.com/piyush6334/portfolio)
