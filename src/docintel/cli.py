"""Command line: docintel index | search | show | stats."""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from typing import List, Optional

from . import __version__
from .index import MODES, DocIndex, IndexNotFound

DEFAULT_DIR = os.environ.get("DOCINTEL_INDEX", ".docintel")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="docintel", description=__doc__)
    parser.add_argument("--version", action="version", version=f"docintel {__version__}")
    parser.add_argument("--index-dir", default=DEFAULT_DIR, help="where the index lives (default: .docintel)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="index files or folders (re-running updates only changed files)")
    p_index.add_argument("paths", nargs="+")
    p_index.add_argument("--no-dense", action="store_true", help="BM25 only; no model download")
    p_index.add_argument("--max-words", type=int, default=200)
    p_index.add_argument("--overlap", type=int, default=40)

    p_search = sub.add_parser("search", help="search the index")
    p_search.add_argument("query")
    p_search.add_argument("-q", "--also", action="append", default=[], metavar="QUERY",
                          help="extra phrasing of the same need; fused with RRF (repeatable)")
    p_search.add_argument("-k", type=int, default=5)
    p_search.add_argument("--mode", choices=MODES, default="hybrid")
    p_search.add_argument("--no-rerank", action="store_true")
    p_search.add_argument("--candidates", type=int, default=50)
    p_search.add_argument("--file", help="only files matching this glob, e.g. 'contracts/*.pdf'")
    p_search.add_argument("--json", action="store_true", help="machine-readable output")
    p_search.add_argument("--full", action="store_true", help="print whole chunks, not excerpts")

    p_show = sub.add_parser("show", help="print a chunk with its neighbours for more context")
    p_show.add_argument("chunk_id", type=int)
    p_show.add_argument("--window", type=int, default=1)
    p_show.add_argument("--json", action="store_true")

    p_stats = sub.add_parser("stats", help="what is in the index")
    p_stats.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (IndexNotFound, FileNotFoundError, RuntimeError, KeyError, ValueError) as error:
        print(f"docintel: {error}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    if args.command == "index":
        index = DocIndex(args.index_dir)
        result = index.build(
            args.paths,
            dense=False if args.no_dense else None,
            max_words=args.max_words,
            overlap=args.overlap,
            progress=lambda message: print(message, file=sys.stderr),
        )
        print(
            f"Indexed {result['files']} files, {result['chunks']} chunks "
            f"(added {result['added']}, updated {result['updated']}, unchanged {result['unchanged']}, "
            f"removed {result['removed']}); retrieval: {'hybrid' if result['dense'] else 'BM25 only'}"
        )
        for line in result["skipped"]:
            print(f"  skipped {line}")
        return 0

    index = DocIndex.load(args.index_dir)

    if args.command == "search":
        hits = index.search(
            args.query, k=args.k, mode=args.mode, rerank=not args.no_rerank,
            candidates=args.candidates, extra_queries=args.also, file_glob=args.file,
        )
        if args.json:
            print(json.dumps({"query": args.query, "also": args.also, "notes": index.notes,
                              "hits": [hit.to_dict() for hit in hits]}, ensure_ascii=False, indent=2))
            return 0
        for note in index.notes:
            print(f"note: {note}", file=sys.stderr)
        if not hits:
            print("No matches.")
        for n, hit in enumerate(hits, start=1):
            ranks = ", ".join(f"{name} #{rank}" for name, rank in sorted(hit.ranks.items()))
            print(f"[{n}] {hit.citation}  (id {hit.chunk_id}, score {hit.score:.3f}; {ranks})")
            body = hit.text if args.full else textwrap.shorten(hit.text, 320, placeholder=" …")
            print(textwrap.indent(textwrap.fill(body, 100), "    "))
        return 0

    if args.command == "show":
        chunks = index.neighbors(args.chunk_id, window=args.window)
        if args.json:
            print(json.dumps(chunks, ensure_ascii=False, indent=2))
            return 0
        for chunk in chunks:
            where = f"p. {chunk['page']}" if chunk.get("page") else (chunk.get("heading") or "")
            marker = ">>" if chunk["id"] == args.chunk_id else "  "
            print(f"{marker} id {chunk['id']} · {chunk['file']} {where}")
            print(textwrap.indent(textwrap.fill(chunk["text"], 100), "   "))
        return 0

    if args.command == "stats":
        info = index.stats()
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(f"{info['files']} files, {info['chunks']} chunks in {info['index_dir']}")
            print(f"dense: {info['embed_model'] or 'off (BM25 only)'}; chunking: {info['chunking']}")
            for name in info["file_list"]:
                print(f"  {name}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
