"""Predict which CFR part governs a complaint, before retrieving from it.

Phase 3 measured a specific failure: reciprocal rank fusion scored 0.0% R@1 on
credit reporting, below both retrievers it fuses, because Reg V's relevance is
spread thinly across many paragraphs (Jaccard overlap 0.08 between what BM25 and
dense retrieval surface) while Reg Z, at 59% of the index, wins the top slot on
consistent agreement. No fusion constant fixes that. The signal that is missing
is which regulation the complaint is even about.

That signal is cheap here. The train split carries 2,391 human-assigned product
labels, and every narrative is already embedded for retrieval, so a k-nearest
neighbour classifier over those embeddings costs one matrix multiply and no new
model. Neighbours vote for *parts* rather than products, since several products
map to the same part and the part is what retrieval needs.

Trained on train only. Evaluated on test. The dev split is where thresholds get
chosen.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embed import Embedder, normalise
from .goldset import parts_for

COMPLAINTS = Path(__file__).parent.parent / "ingest" / "data" / "complaints.jsonl"

# Neighbourhood size. Large enough that a single atypical narrative cannot swing
# a prediction, small enough to stay local in a 12-product space.
K = 25


@dataclass
class Prediction:
    parts: list[str]           # selected parts, most likely first
    mass: dict[str, float]     # normalised vote mass per part
    confidence: float          # mass of the top part


class PartClassifier:
    """kNN over train-split complaint embeddings, voting for CFR parts."""

    def __init__(
        self,
        embedder: Embedder,
        *,
        split: str = "train",
        k: int = K,
        source: Path = COMPLAINTS,
    ) -> None:
        self.embedder = embedder
        self.k = k

        rows = [json.loads(line) for line in source.open()]
        train = [
            row
            for row in rows
            if row.get("split") == split and parts_for(row.get("product"))
        ]
        if not train:
            raise SystemExit(f"no usable {split}-split rows in {source}")

        self.labels: list[frozenset[str]] = [
            frozenset(parts_for(row["product"])) for row in train
        ]
        self.matrix = normalise(self.embedder.embed([r["narrative"] for r in train]))
        self.parts = sorted({p for label in self.labels for p in label})

        # One-hot label matrix, row-normalised so a complaint whose product maps
        # to two parts (Mortgage -> 1024 and 1026) splits its vote instead of
        # counting twice.
        index = {part: i for i, part in enumerate(self.parts)}
        self.label_matrix = np.zeros((len(train), len(self.parts)), dtype=np.float32)
        for row_index, label in enumerate(self.labels):
            for part in label:
                self.label_matrix[row_index, index[part]] = 1.0 / len(label)

    def _vote(self, query_vectors: np.ndarray) -> np.ndarray:
        """Similarity-weighted part votes for each query. Returns (n, n_parts)."""
        similarity = normalise(query_vectors) @ self.matrix.T
        neighbours = np.argpartition(-similarity, min(self.k, similarity.shape[1] - 1))[
            :, : self.k
        ]

        votes = np.zeros((query_vectors.shape[0], len(self.parts)), dtype=np.float32)
        for row in range(query_vectors.shape[0]):
            picked = neighbours[row]
            # Similarities are cosine in [-1, 1]; clip so a distant neighbour
            # cannot cast a negative vote.
            weights = np.clip(similarity[row, picked], 0.0, None)
            votes[row] = weights @ self.label_matrix[picked]

        totals = votes.sum(axis=1, keepdims=True)
        return votes / np.maximum(totals, 1e-9)

    def predict_many(
        self, narratives: list[str], *, coverage: float = 0.80, max_parts: int = 2
    ) -> list[Prediction]:
        """Smallest set of parts whose vote mass reaches `coverage`.

        Selecting a set rather than a single part is deliberate: a hard filter on
        one wrong part drops recall to zero for that query, and mortgage
        complaints legitimately span two parts. `coverage` is the dial between
        precision and that risk, and it is tuned on dev.
        """
        vectors = self.embedder.embed(narratives)
        votes = self._vote(vectors)

        out = []
        for row in votes:
            order = np.argsort(-row)
            chosen, cumulative = [], 0.0
            for position in order:
                chosen.append(self.parts[position])
                cumulative += float(row[position])
                if cumulative >= coverage or len(chosen) >= max_parts:
                    break
            out.append(
                Prediction(
                    parts=chosen,
                    mass={self.parts[i]: float(row[i]) for i in range(len(self.parts))},
                    confidence=float(row[order[0]]),
                )
            )
        return out

    def predict(self, narrative: str, **kwargs) -> Prediction:
        return self.predict_many([narrative], **kwargs)[0]
