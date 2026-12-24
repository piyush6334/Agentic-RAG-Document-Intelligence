"""Okapi BM25 over an inverted index. No dependencies beyond the standard library."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

_TOKEN = re.compile(r"\w+", re.UNICODE)

STOPWORDS = frozenset(
    """a an and are as at be but by for from has have how i if in into is it its of on or
    that the their there these this to was were what when where which who why will with
    you your""".split()
)


def s_stem(token: str) -> str:
    """Harman's S-stemmer (1991): folds English plurals only, so it rarely over-stems."""
    if len(token) <= 3 or not token.isalpha():
        return token
    if token.endswith("ies") and not token.endswith(("eies", "aies")):
        return token[:-3] + "y"
    if token.endswith("es") and not token.endswith(("aes", "ees", "oes")):
        return token[:-1]
    if token.endswith("s") and not token.endswith(("us", "ss")):
        return token[:-1]
    return token


def tokenize(text: str) -> List[str]:
    return [s_stem(token) for token in _TOKEN.findall(text.lower()) if token not in STOPWORDS]


class BM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.postings: Dict[str, List[Tuple[int, int]]] = {}
        self.doc_len: List[int] = []
        self.avg_len = 0.0

    @property
    def size(self) -> int:
        return len(self.doc_len)

    def fit(self, documents: Sequence[str]) -> "BM25":
        postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self.doc_len = []
        for doc_id, text in enumerate(documents):
            counts = Counter(tokenize(text))
            self.doc_len.append(sum(counts.values()))
            for term, tf in counts.items():
                postings[term].append((doc_id, tf))
        self.postings = dict(postings)
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        return self

    def idf(self, term: str) -> float:
        term = s_stem(term.lower())
        df = len(self.postings.get(term, ()))
        return math.log(1.0 + (self.size - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> Dict[int, float]:
        result: Dict[int, float] = defaultdict(float)
        if not self.size:
            return result
        for term in set(tokenize(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for doc_id, tf in postings:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / (self.avg_len or 1.0))
                result[doc_id] += idf * tf * (self.k1 + 1) / (tf + norm)
        return result

    def top_k(self, query: str, k: int) -> List[Tuple[int, float]]:
        scored = self.scores(query)
        return sorted(scored.items(), key=lambda item: (-item[1], item[0]))[:k]
