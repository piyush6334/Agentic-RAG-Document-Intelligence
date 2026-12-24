# Docflow — Agentic RAG for Document Intelligence

Architecture write-up of **Docflow**, a production agentic RAG system I built end to end as a
Generative AI / ML Engineer at Saatirmind Softech (Jul 2025 – Jul 2026).

> **What this document is:** a design write-up covering the architecture, request flow, design choices
> and lessons learned.
> **What it is not:** company code, data, prompts or client details. Those stay with the company.
> The code in this repository ([`docintel`](../README.md)) is an independent, from-scratch
> implementation of the same retrieval ideas. See also my [portfolio](https://github.com/piyush6334/portfolio).

## At a glance

| Area | Design |
|---|---|
| Goal | Answer questions over a document collection, with every answer grounded in, and traceable to, the source text |
| Retrieval | Hybrid: dense (embeddings in Pinecone) + sparse (BM25), merged with Reciprocal Rank Fusion |
| Precision | Cross-encoder reranking of the merged candidates before answer generation |
| Grounding | Chunk-level source attribution on every answer |
| Serving | Async FastAPI microservice, Pydantic v2, 5 REST endpoints |
| Isolation | Namespace-isolated Pinecone vector stores |
| Latency | End-to-end query latency under 1.5 s |
| Operations | All services Dockerized; every agent action and reranker score logged; React monitoring dashboard |

## Architecture

### Ingestion

```mermaid
flowchart LR
    D["Documents"] --> C["Chunking<br/>with chunk metadata"]
    C --> E["Embedding model"]
    E --> P[("Pinecone<br/>isolated namespaces")]
    C --> B[("BM25 index")]
```

### Query

```mermaid
flowchart LR
    U["Client"] --> API["FastAPI service<br/>async, Pydantic v2"]
    API --> AG["Agent layer"]
    AG --> DR["Dense retrieval"]
    AG --> SR["Sparse retrieval<br/>BM25"]
    P[("Pinecone")] --> DR
    B[("BM25 index")] --> SR
    DR --> F["Reciprocal Rank Fusion"]
    SR --> F
    F --> R["Cross-encoder reranker"]
    R --> G["LLM answer generation<br/>with chunk citations"]
    G --> API
    AG -.-> L[("Logs<br/>agent actions, reranker scores")]
    R -.-> L
    L --> M["React monitoring dashboard"]
```

### Request flow

1. A query reaches the async FastAPI service, where Pydantic v2 models validate the request.
2. The agent layer orchestrates the query. Every action it takes is logged.
3. Dense retrieval (Pinecone) and sparse retrieval (BM25) each return a ranked list of candidate chunks.
4. Reciprocal Rank Fusion merges the two lists into one ranking.
5. A cross-encoder re-scores the merged candidates, and the scores are logged.
6. The top chunks go to the LLM, which writes the answer. The response carries chunk-level source
   attribution, so each claim can be checked against the passage it came from.
7. The logs feed a React dashboard used for auditing and production monitoring.

## Design choices

| Choice | Alternative | Why |
|---|---|---|
| Hybrid retrieval (BM25 + dense) | Dense search only | Dense search matches meaning but can miss exact tokens such as IDs, codes and names. BM25 matches those exactly. Together they cover both kinds of query. |
| Reciprocal Rank Fusion | Weighted sum of scores | BM25 scores and vector similarities are on different scales. RRF combines by rank, so no score calibration or weight tuning is needed. |
| Cross-encoder reranking | Use the merged order as is | A cross-encoder reads the query and the chunk together, which ranks more precisely than comparing two separate embeddings. Running it only on the merged candidates keeps its cost bounded. |
| Chunk-level source attribution | Document-level citations | A reader can verify an answer against the exact passage, which matters for auditing. |
| Namespace-isolated vector stores | One shared index with metadata filters | Isolation keeps collections apart by construction, and one collection can be queried, updated or removed without touching the others. |
| Async FastAPI with Pydantic v2 | Synchronous framework | Most request time is spent waiting on network calls to the vector store and the models. Async keeps the service responsive under concurrent requests, and Pydantic gives typed, validated request and response contracts. |
| Log every agent action and reranker score | Log only final answers | When an answer is wrong, the logs show which step failed: retrieval, reranking or generation. |
| Docker for every service | Manual environment setup | The same environment runs in development and production. |

## What I learned

- **Retrieval sets the ceiling.** If the right chunk is not among the candidates, no prompt can fix the
  answer. Looking at retrieval and reranker scores was the fastest way to find the real problem.
- **Hybrid search is cheap insurance.** Queries with exact identifiers are common in real documents, and
  BM25 handles them where embeddings alone can drift.
- **Precision costs latency.** The reranker adds the most precision and also real time per request, so the
  candidate set has to stay small to keep the whole query under the latency budget.
- **Observability is a feature.** With every agent action and score logged, "this answer looks wrong"
  becomes a concrete question about one step, not guesswork.
- **Citations build trust.** Users accept answers far more readily when they can open the exact source
  passage.

## Next steps (in my public projects)

- An offline evaluation set with retrieval metrics (recall@k) and answer faithfulness, run in CI.
- Per-request tracing of latency and cost for each stage.
- Parsing of tables and scanned pages, and date-aware versioning of documents.

## Tech stack

Python · FastAPI · Pydantic v2 · Pinecone · BM25 · Reciprocal Rank Fusion · cross-encoder reranker ·
LLM · Docker · React

## Confidentiality

This write-up describes the architecture at a general level. It contains no source code, data, prompts,
credentials or client information from Saatirmind Softech.

## Author

**Piyush Kumar** · AI Engineer · [LinkedIn](https://www.linkedin.com/in/piyush-kumar-iiita/) ·
[Portfolio](https://github.com/piyush6334/portfolio)
