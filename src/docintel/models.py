"""Optional neural components (dense embeddings, cross-encoder) via fastembed / ONNX Runtime.

Both run on CPU, download once to the fastembed cache, and need no API key.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

# BGE v1.5 recommends this instruction on short queries when retrieving passages.
QUERY_INSTRUCTIONS = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


def models_available() -> bool:
    try:
        import fastembed  # noqa: F401
    except ImportError:
        return False
    return True


class DenseEncoder:
    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL, batch_size: int = 64):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = TextEmbedding(model_name)
        self._query_prefix = QUERY_INSTRUCTIONS.get(model_name, "")

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = np.array(list(self._model.embed(list(texts), batch_size=self.batch_size)), dtype=np.float32)
        return _normalize(vectors)

    def encode_query(self, text: str) -> np.ndarray:
        vector = np.array(list(self._model.embed([self._query_prefix + text]))[0], dtype=np.float32)
        return _normalize(vector[None, :])[0]


class CrossEncoder:
    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL, batch_size: int = 32):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = TextCrossEncoder(model_name)

    def score(self, query: str, passages: Sequence[str]) -> List[float]:
        if not passages:
            return []
        logits = np.array(list(self._model.rerank(query, list(passages), batch_size=self.batch_size)))
        return [float(p) for p in 1.0 / (1.0 + np.exp(-logits))]  # sigmoid: 0-1 relevance


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
