"""Dense retrieval over the regulation corpus.

Cosine similarity against a normalised matrix. At 10 K nodes an exact matmul
takes a few milliseconds, so there is no reason to approximate; the HNSW index
described in the design doc only becomes necessary once this moves to Postgres
and the corpus grows past a few hundred thousand rows. Results are identical
either way, which keeps the ablation honest about what changed.
"""

from __future__ import annotations

import numpy as np

from .corpus import Corpus
from .embed import Embedder, normalise


class VectorIndex:
    def __init__(self, corpus: Corpus, embedder: Embedder) -> None:
        self.corpus = corpus
        self.embedder = embedder
        self.matrix = normalise(
            embedder.embed([doc.text for doc in corpus.docs])
        )
        self._mask_cache: dict[frozenset[str], np.ndarray] = {}

    def part_mask(self, parts: frozenset[str]) -> np.ndarray:
        if parts not in self._mask_cache:
            self._mask_cache[parts] = np.fromiter(
                (doc.part in parts for doc in self.corpus.docs),
                dtype=bool,
                count=len(self.corpus.docs),
            )
        return self._mask_cache[parts]

    def search_vector(
        self,
        query_vector: np.ndarray,
        k: int = 50,
        allowed_parts: frozenset[str] | None = None,
        boost: float = 0.0,
    ) -> list[tuple[str, float]]:
        query = query_vector / max(float(np.linalg.norm(query_vector)), 1e-9)
        scores = self.matrix @ query

        if allowed_parts:
            mask = self.part_mask(allowed_parts)
            if boost <= 0.0:
                # Cosine can be negative, so excluded docs go to -inf rather
                # than 0 -- zeroing them would rank them above genuine negatives.
                scores = np.where(mask, scores, -np.inf)
            else:
                scores = np.where(mask, scores, scores - (1.0 - boost))

        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [
            (self.corpus.docs[i].node_id, float(scores[i]))
            for i in top
            if np.isfinite(scores[i])
        ]

    def search(
        self,
        query: str,
        k: int = 50,
        allowed_parts: frozenset[str] | None = None,
        boost: float = 0.0,
    ) -> list[tuple[str, float]]:
        return self.search_vector(
            self.embedder.embed([query])[0], k, allowed_parts, boost
        )

    def search_many(self, queries: list[str], k: int = 50) -> list[list[tuple[str, float]]]:
        """Batched search: one matmul for the whole query set."""
        vectors = normalise(self.embedder.embed(queries))
        scores = vectors @ self.matrix.T
        results = []
        for row in scores:
            top = np.argpartition(-row, min(k, len(row) - 1))[:k]
            top = top[np.argsort(-row[top])]
            results.append([(self.corpus.docs[i].node_id, float(row[i])) for i in top])
        return results
