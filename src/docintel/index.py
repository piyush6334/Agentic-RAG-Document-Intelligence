"""The document index: incremental build, persistence, hybrid search, reranking, context expansion."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from .bm25 import BM25
from .chunking import chunk_sections
from .fusion import rrf
from .models import DEFAULT_EMBED_MODEL, DEFAULT_RERANK_MODEL, models_available
from .parsing import SUPPORTED, parse_file

INDEX_VERSION = 1
MODES = ("hybrid", "bm25", "dense")


@dataclass
class Hit:
    chunk_id: int
    file: str
    page: Optional[int]
    heading: Optional[str]
    text: str
    score: float
    ranks: Dict[str, int] = field(default_factory=dict)  # best rank per retriever, e.g. {"bm25": 1, "dense": 4}

    @property
    def citation(self) -> str:
        if self.page is not None:
            return f"{self.file}, p. {self.page}"
        if self.heading:
            return f"{self.file}, § {self.heading}"
        return self.file

    def to_dict(self) -> dict:
        data = asdict(self)
        data["citation"] = self.citation
        return data


class IndexNotFound(FileNotFoundError):
    pass


class DocIndex:
    def __init__(
        self,
        index_dir: os.PathLike = ".docintel",
        embed_model: str = DEFAULT_EMBED_MODEL,
        rerank_model: str = DEFAULT_RERANK_MODEL,
    ):
        self.index_dir = Path(index_dir)
        self.embed_model = embed_model
        self.rerank_model = rerank_model
        self.chunks: List[dict] = []
        self.files: Dict[str, dict] = {}
        self.embeddings: Optional[np.ndarray] = None
        self.settings: dict = {}
        self.notes: List[str] = []  # warnings from the last call, e.g. fallbacks
        self._bm25: Optional[BM25] = None
        self._encoder = None
        self._reranker = None

    # ------------------------------------------------------------------ build

    @classmethod
    def from_records(cls, records: Sequence[dict], dense: bool = True, **kwargs) -> "DocIndex":
        """In-memory index from pre-chunked records ({"file", "text", optional "page"/"heading"})."""
        index = cls(**kwargs)
        index.chunks = [
            {"id": i, "file": r["file"], "path": r.get("path", r["file"]), "page": r.get("page"),
             "heading": r.get("heading"), "ord": r.get("ord", 0), "text": r["text"]}
            for i, r in enumerate(records)
        ]
        if dense:
            index.embeddings = index._get_encoder().encode_passages([c["text"] for c in index.chunks])
            index.settings["embed_model"] = index.embed_model
        return index

    def build(
        self,
        paths: Sequence[os.PathLike],
        dense: Optional[bool] = None,
        max_words: int = 200,
        overlap: int = 40,
        progress: Optional[Callable[[str], None]] = None,
    ) -> dict:
        """Index exactly the supported files under `paths`, reusing work for unchanged files."""
        say = progress or (lambda message: None)
        self.notes = []
        if dense is None:
            dense = models_available()
        elif dense and not models_available():
            raise RuntimeError('Dense retrieval needs fastembed: pip install "docintel[models]"')

        if self.index_dir.exists() and (self.index_dir / "manifest.json").exists():
            self._load()
        chunking = {"max_words": max_words, "overlap": overlap}
        if self.settings.get("chunking") != chunking:
            self.files = {}  # chunking changed: everything must be re-chunked
        same_model = dense and self.settings.get("embed_model") == self.embed_model and self.embeddings is not None

        found = self._discover(paths)
        old_by_file: Dict[str, List[int]] = {}
        for position, chunk in enumerate(self.chunks):
            old_by_file.setdefault(chunk["file"], []).append(position)

        new_chunks: List[dict] = []
        reused_rows: List[Optional[int]] = []
        stats = {"added": 0, "updated": 0, "unchanged": 0, "removed": 0, "skipped": []}
        new_files: Dict[str, dict] = {}
        for display, absolute in found:
            digest = _sha256(absolute)
            previous = self.files.get(display)
            if previous and previous["sha256"] == digest and display in old_by_file:
                stats["unchanged"] += 1
                for position in old_by_file[display]:
                    new_chunks.append(dict(self.chunks[position]))
                    reused_rows.append(position if same_model else None)
                new_files[display] = previous
                continue
            say(f"parsing {display}")
            try:
                sections = parse_file(absolute)
            except Exception as error:  # a broken file should not stop the whole build
                stats["skipped"].append(f"{display}: {error}")
                continue
            pieces = chunk_sections(sections, max_words=max_words, overlap=overlap)
            if not pieces:
                stats["skipped"].append(f"{display}: no extractable text (scanned PDF?)")
                continue
            stats["updated" if previous else "added"] += 1
            for ordinal, piece in enumerate(pieces):
                new_chunks.append({"file": display, "path": str(absolute), "page": piece.page,
                                   "heading": piece.heading, "ord": ordinal, "text": piece.text})
                reused_rows.append(None)
            new_files[display] = {"sha256": digest, "chunks": len(pieces)}
        stats["removed"] = len(set(self.files) - set(new_files))

        for i, chunk in enumerate(new_chunks):
            chunk["id"] = i
        embeddings = None
        if dense and new_chunks:
            to_encode = [i for i, row in enumerate(reused_rows) if row is None]
            dim = self.embeddings.shape[1] if same_model else None
            fresh = np.zeros((0, 0), dtype=np.float32)
            if to_encode:
                say(f"embedding {len(to_encode)} chunks with {self.embed_model}")
                fresh = self._get_encoder().encode_passages([new_chunks[i]["text"] for i in to_encode])
                dim = fresh.shape[1]
            embeddings = np.zeros((len(new_chunks), dim), dtype=np.float32)
            for i, row in enumerate(reused_rows):
                if row is not None:
                    embeddings[i] = self.embeddings[row]
            for j, i in enumerate(to_encode):
                embeddings[i] = fresh[j]

        self.chunks, self.files, self.embeddings = new_chunks, new_files, embeddings
        self.settings = {"chunking": chunking, "embed_model": self.embed_model if dense else None}
        self._bm25 = None
        self.save()
        stats["files"] = len(new_files)
        stats["chunks"] = len(new_chunks)
        stats["dense"] = bool(dense)
        return stats

    def _discover(self, paths: Sequence[os.PathLike]) -> List[tuple]:
        index_dir = self.index_dir.resolve()
        seen = {}
        for raw in paths:
            path = Path(raw).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"No such file or folder: {raw}")
            candidates: Iterable[Path] = [path] if path.is_file() else sorted(path.rglob("*"))
            for candidate in candidates:
                if not candidate.is_file() or candidate.suffix.lower() not in SUPPORTED:
                    continue
                absolute = candidate.resolve()
                parts = candidate.relative_to(path).parts if path.is_dir() else ()
                if any(part.startswith(".") for part in parts) or index_dir in absolute.parents:
                    continue
                seen.setdefault(_display_path(absolute), absolute)
        return sorted(seen.items())

    # ------------------------------------------------------------ persistence

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "version": INDEX_VERSION,
            "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "settings": self.settings,
            "files": self.files,
        }
        with open(self.index_dir / "chunks.jsonl", "w", encoding="utf-8") as handle:
            for chunk in self.chunks:
                handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        vectors = self.index_dir / "embeddings.npy"
        if self.embeddings is not None:
            np.save(vectors, self.embeddings)
        elif vectors.exists():
            vectors.unlink()
        (self.index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: os.PathLike = ".docintel", **kwargs) -> "DocIndex":
        index = cls(index_dir, **kwargs)
        if not (index.index_dir / "manifest.json").exists():
            raise IndexNotFound(f"No index at {index.index_dir}. Run: docintel index <folder>")
        index._load()
        return index

    def _load(self) -> None:
        manifest = json.loads((self.index_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("version") != INDEX_VERSION:
            raise RuntimeError("Index was made by a different docintel version; rebuild it.")
        self.settings = manifest.get("settings", {})
        self.files = manifest.get("files", {})
        with open(self.index_dir / "chunks.jsonl", encoding="utf-8") as handle:
            self.chunks = [json.loads(line) for line in handle if line.strip()]
        vectors = self.index_dir / "embeddings.npy"
        self.embeddings = np.load(vectors) if vectors.exists() else None
        if self.settings.get("embed_model"):
            self.embed_model = self.settings["embed_model"]
        self._bm25 = None

    # ----------------------------------------------------------------- search

    def search(
        self,
        query: str,
        k: int = 5,
        mode: str = "hybrid",
        rerank: bool = True,
        candidates: int = 50,
        extra_queries: Sequence[str] = (),
        file_glob: Optional[str] = None,
    ) -> List[Hit]:
        """Retrieve top-k chunks. Every query (main + extra) is run through each retriever and all
        ranked lists are fused with RRF. The cross-encoder then rescores the fused candidates; with
        reranking on, `score` is a 0-1 relevance probability, otherwise the RRF score."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.notes = []
        if not self.chunks:
            return []
        if mode in ("dense", "hybrid") and self.embeddings is None:
            if mode == "dense":
                raise RuntimeError("This index has no embeddings; rebuild with dense retrieval on.")
            self.notes.append("no embeddings in index: BM25 only")
            mode = "bm25"
        if mode in ("dense", "hybrid") and not models_available():
            if mode == "dense":
                raise RuntimeError('Dense retrieval needs fastembed: pip install "docintel[models]"')
            self.notes.append("fastembed not installed: BM25 only")
            mode = "bm25"

        allowed = None
        if file_glob:
            allowed = {c["id"] for c in self.chunks if fnmatch.fnmatch(c["file"], file_glob)}
            if not allowed:
                return []
        queries = [query, *[q for q in extra_queries if q.strip()]]
        rankings: List[List[int]] = []
        best_rank: Dict[int, Dict[str, int]] = {}

        def record(name: str, ranking: List[int]) -> None:
            rankings.append(ranking)
            for rank, chunk_id in enumerate(ranking, start=1):
                ranks = best_rank.setdefault(chunk_id, {})
                ranks[name] = min(ranks.get(name, rank), rank)

        for q in queries:
            if mode in ("bm25", "hybrid"):
                scored = self._get_bm25().scores(q)
                ordered = sorted(scored.items(), key=lambda item: (-item[1], item[0]))
                record("bm25", [i for i, _ in ordered if allowed is None or i in allowed][:candidates])
            if mode in ("dense", "hybrid"):
                similarity = self.embeddings @ self._get_encoder().encode_query(q)
                if allowed is not None:
                    mask = np.full(similarity.shape, -np.inf, dtype=np.float32)
                    mask[list(allowed)] = 0.0
                    similarity = similarity + mask
                top = np.argsort(-similarity)[:candidates]
                record("dense", [int(i) for i in top if np.isfinite(similarity[i])])

        fused = rrf(rankings)[:candidates]
        if not fused:
            return []
        ids = [int(i) for i, _ in fused]
        scores = [s for _, s in fused]
        if rerank:
            if models_available():
                # Score against every phrasing and keep the best, so a paraphrase the agent
                # supplied (e.g. "work from home" for "WFH") can rescue a good passage.
                texts = [self.chunks[i]["text"] for i in ids]
                per_query = [self._get_reranker().score(q, texts) for q in queries]
                scores = [max(column) for column in zip(*per_query)]
                order = sorted(range(len(ids)), key=lambda j: -scores[j])
                ids, scores = [ids[j] for j in order], [scores[j] for j in order]
            else:
                self.notes.append("fastembed not installed: no reranking")
        return [self._hit(i, s, best_rank.get(i, {})) for i, s in zip(ids[:k], scores[:k])]

    def get(self, chunk_id: int) -> dict:
        if not 0 <= chunk_id < len(self.chunks):
            raise KeyError(f"No chunk {chunk_id}")
        return self.chunks[chunk_id]

    def neighbors(self, chunk_id: int, window: int = 1) -> List[dict]:
        """The chunk plus up to `window` chunks before and after it in the same file."""
        centre = self.get(chunk_id)
        low, high = centre["ord"] - window, centre["ord"] + window
        return [c for c in self.chunks if c["file"] == centre["file"] and low <= c["ord"] <= high]

    def stats(self) -> dict:
        return {
            "index_dir": str(self.index_dir),
            "files": len(self.files),
            "chunks": len(self.chunks),
            "dense": self.embeddings is not None,
            "embed_model": self.settings.get("embed_model"),
            "chunking": self.settings.get("chunking"),
            "file_list": sorted(self.files),
        }

    # -------------------------------------------------------------- internals

    def _hit(self, chunk_id: int, score: float, ranks: Dict[str, int]) -> Hit:
        c = self.chunks[chunk_id]
        return Hit(chunk_id, c["file"], c.get("page"), c.get("heading"), c["text"], float(score), dict(ranks))

    def _get_bm25(self) -> BM25:
        if self._bm25 is None:
            self._bm25 = BM25().fit([_bm25_text(c) for c in self.chunks])
        return self._bm25

    def _get_encoder(self):
        if self._encoder is None:
            from .models import DenseEncoder

            self._encoder = DenseEncoder(self.embed_model)
        return self._encoder

    def _get_reranker(self):
        if self._reranker is None:
            from .models import CrossEncoder

            self._reranker = CrossEncoder(self.rerank_model)
        return self._reranker


def _bm25_text(chunk: dict) -> str:
    # Headings and file names carry strong signal for keyword search.
    name = Path(chunk["file"])
    stem = name.stem.replace("_", " ").replace("-", " ") if name.suffix.lower() in SUPPORTED else ""
    return " ".join(filter(None, [stem, chunk.get("heading"), chunk["text"]]))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _display_path(absolute: Path) -> str:
    try:
        return str(absolute.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(absolute)
