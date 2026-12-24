"""Benchmark docintel's retrieval modes on a BEIR dataset (default: SciFact, test split).

    python eval/run_beir.py                 # downloads ~3 MB once into eval/data/
    python eval/run_beir.py --dataset nfcorpus

Writes eval/results_<dataset>.json and prints a Markdown table.
Metrics follow BEIR conventions (nDCG@10 with graded qrels, Recall@100 / Recall@10, MRR@10).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import platform
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from docintel.index import DocIndex

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
DATA = Path(__file__).parent / "data"


def load(name: str):
    folder = DATA / name
    if not folder.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name} ...", file=sys.stderr)
        with urllib.request.urlopen(BEIR_URL.format(name=name), timeout=120) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        for member in archive.namelist():  # extract only the files we need, by name
            if member.endswith(("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")):
                target = DATA / member
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(member))
    corpus = [json.loads(line) for line in open(folder / "corpus.jsonl", encoding="utf-8")]
    queries = {q["_id"]: q["text"] for q in map(json.loads, open(folder / "queries.jsonl", encoding="utf-8"))}
    qrels: dict = {}
    with open(folder / "qrels" / "test.tsv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    return corpus, {q: queries[q] for q in qrels}, qrels


def ndcg_at(ranked, relevant, k=10):
    dcg = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr_at(ranked, relevant, k=10):
    for i, d in enumerate(ranked[:k]):
        if d in relevant:
            return 1.0 / (i + 1)
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--candidates", type=int, default=100, help="fused pool size; reranker sees this many")
    args = parser.parse_args()

    corpus, queries, qrels = load(args.dataset)
    records = [{"file": d["_id"], "heading": d.get("title") or None, "text": d["text"]} for d in corpus]
    print(f"{args.dataset}: {len(records)} docs, {len(queries)} test queries", file=sys.stderr)

    index = DocIndex.from_records(records, dense=False)
    start = time.perf_counter()
    # Titles matter for these corpora: the dense model sees "title. text", as the BM25 side does.
    index.embeddings = index._get_encoder().encode_passages(
        [f"{r['heading']}. {r['text']}" if r["heading"] else r["text"] for r in records]
    )
    embed_seconds = time.perf_counter() - start

    configs = [
        ("BM25", dict(mode="bm25", rerank=False)),
        ("Dense (bge-small-en-v1.5)", dict(mode="dense", rerank=False)),
        ("Hybrid: BM25 + dense, RRF", dict(mode="hybrid", rerank=False)),
        ("Hybrid + cross-encoder rerank", dict(mode="hybrid", rerank=True)),
    ]
    results = []
    for label, options in configs:
        totals = {"ndcg@10": 0.0, "recall@10": 0.0, "recall@100": 0.0, "mrr@10": 0.0}
        start = time.perf_counter()
        for qid, text in queries.items():
            hits = index.search(text, k=100, candidates=args.candidates, **options)
            ranked = [index.chunks[h.chunk_id]["file"] for h in hits]
            relevant = qrels[qid]
            totals["ndcg@10"] += ndcg_at(ranked, relevant)
            totals["recall@10"] += recall_at(ranked, relevant, 10)
            totals["recall@100"] += recall_at(ranked, relevant, 100)
            totals["mrr@10"] += mrr_at(ranked, relevant)
        elapsed = time.perf_counter() - start
        row = {"config": label, **{m: round(v / len(queries), 4) for m, v in totals.items()},
               "ms_per_query": round(1000 * elapsed / len(queries), 1)}
        results.append(row)
        print(row, file=sys.stderr)

    meta = {
        "dataset": args.dataset, "split": "test", "docs": len(records), "queries": len(queries),
        "candidates": args.candidates, "embed_seconds": round(embed_seconds, 1),
        "machine": f"{platform.machine()} {platform.system()} (CPU only)", "python": platform.python_version(),
        "date": time.strftime("%Y-%m-%d"),
    }
    out = Path(__file__).parent / f"results_{args.dataset}.json"
    out.write_text(json.dumps({"meta": meta, "results": results}, indent=2))

    print(f"\n{args.dataset} test, {len(records)} docs, {len(queries)} queries, {meta['machine']}\n")
    print("| Retrieval | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | ms / query |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in results:
        print(f"| {r['config']} | {r['ndcg@10']:.3f} | {r['recall@10']:.3f} | {r['recall@100']:.3f} "
              f"| {r['mrr@10']:.3f} | {r['ms_per_query']} |")


if __name__ == "__main__":
    np.random.seed(0)
    main()
