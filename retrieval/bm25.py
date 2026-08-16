"""Okapi BM25 over the regulation corpus.

The lexical half of hybrid retrieval, and not a formality. A consumer who writes
"section 1026.13" or "billing error" needs an exact hit, and dense embeddings
routinely miss both -- the first because numbers embed poorly, the second
because the phrase is a legal term of art whose vector neighbours are
semantically close but legally wrong.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from .corpus import Corpus

K1 = 1.2
B = 0.75

# Keep "1026.13" and "806" intact: citation numerals are high-signal tokens and
# splitting on the period would destroy them.
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)+|\d+")

STOPWORDS = frozenset(
    """a an and are as at be but by for from has have i if in into is it its of on or
    that the their there these they this to was were will with would you your me my
    our we he she his her them any such other than then when which who whom been being
    do does did not no nor so too very can could should may might must shall""".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class BM25:
    def __init__(self, corpus: Corpus) -> None:
        self.corpus = corpus
        self.doc_tokens = [tokenize(doc.text) for doc in corpus.docs]
        self.doc_len = np.array([len(t) for t in self.doc_tokens], dtype=np.float32)
        self.avg_len = float(self.doc_len.mean()) if len(self.doc_len) else 0.0

        # Inverted index: term -> (doc indices, term frequencies)
        postings: dict[str, list[tuple[int, int]]] = {}
        for index, tokens in enumerate(self.doc_tokens):
            for term, count in Counter(tokens).items():
                postings.setdefault(term, []).append((index, count))

        total = len(corpus.docs)
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.idf: dict[str, float] = {}
        for term, entries in postings.items():
            indices = np.fromiter((i for i, _ in entries), dtype=np.int32, count=len(entries))
            counts = np.fromiter((c for _, c in entries), dtype=np.float32, count=len(entries))
            self.postings[term] = (indices, counts)
            df = len(entries)
            self.idf[term] = math.log(1 + (total - df + 0.5) / (df + 0.5))

        self._norm = K1 * (1 - B + B * self.doc_len / (self.avg_len or 1.0))
        self._mask_cache: dict[frozenset[str], np.ndarray] = {}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.corpus.docs), dtype=np.float32)
        for term, query_count in Counter(tokenize(query)).items():
            entry = self.postings.get(term)
            if entry is None:
                continue
            indices, counts = entry
            contribution = self.idf[term] * (counts * (K1 + 1)) / (counts + self._norm[indices])
            # A term repeated in the query is weighted, but sub-linearly: a
            # complaint that says "credit" nine times is not nine times as much
            # about credit.
            out[indices] += contribution * (1.0 + math.log(query_count))
        return out

    def part_mask(self, parts: frozenset[str]) -> np.ndarray:
        if parts not in self._mask_cache:
            self._mask_cache[parts] = np.fromiter(
                (doc.part in parts for doc in self.corpus.docs),
                dtype=bool,
                count=len(self.corpus.docs),
            )
        return self._mask_cache[parts]

    def search(
        self,
        query: str,
        k: int = 50,
        allowed_parts: frozenset[str] | None = None,
        boost: float = 0.0,
    ) -> list[tuple[str, float]]:
        """Rank documents, optionally restricted or biased toward `allowed_parts`.

        boost = 0 excludes everything outside the allowed parts (hard filter);
        boost > 0 keeps them but scales them down (soft filter), so a wrong
        prediction degrades the ranking instead of emptying it.
        """
        scores = self.scores(query)
        if not scores.any():
            return []

        if allowed_parts:
            mask = self.part_mask(allowed_parts)
            if boost <= 0.0:
                scores = np.where(mask, scores, 0.0)
            else:
                scores = np.where(mask, scores, scores * boost)
            if not scores.any():
                return []

        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [
            (self.corpus.docs[i].node_id, float(scores[i]))
            for i in top
            if scores[i] > 0
        ]
