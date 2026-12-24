"""Split sections into overlapping word windows that never cross a page or heading."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional

from .parsing import Section


@dataclass
class Chunk:
    text: str
    page: Optional[int]
    heading: Optional[str]


def chunk_sections(sections: Iterable[Section], max_words: int = 200, overlap: int = 40) -> List[Chunk]:
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if not 0 <= overlap < max_words:
        raise ValueError("overlap must be >= 0 and smaller than max_words")

    chunks: List[Chunk] = []
    step = max_words - overlap
    for section in sections:
        words = re.sub(r"\s+", " ", section.text).strip().split(" ")
        words = [word for word in words if word]
        if not words:
            continue
        start = 0
        while True:
            window = words[start : start + max_words]
            chunks.append(Chunk(" ".join(window), section.page, section.heading))
            if start + max_words >= len(words):
                break
            start += step
    return chunks
