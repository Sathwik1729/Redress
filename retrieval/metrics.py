"""Ranking metrics.

Relevance here is binary and graded only by position, so nDCG uses the standard
binary-gain form. With part-level ground truth many results are relevant, which
is exactly why recall@10 alone is not enough -- MRR and nDCG are what separate a
retriever that puts the right regulation first from one that merely includes it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def recall_at_k(relevance: list[bool], k: int) -> float:
    """Did at least one relevant node make the top k?

    Set-recall against the full relevant pool is meaningless here: hundreds of
    nodes share a part, so it would be dominated by pool size rather than rank
    quality. Hit-rate is the informative reading.
    """
    return 1.0 if any(relevance[:k]) else 0.0


def precision_at_k(relevance: list[bool], k: int) -> float:
    window = relevance[:k]
    return sum(window) / len(window) if window else 0.0


def reciprocal_rank(relevance: list[bool]) -> float:
    for position, hit in enumerate(relevance, start=1):
        if hit:
            return 1.0 / position
    return 0.0


def ndcg_at_k(relevance: list[bool], k: int) -> float:
    window = relevance[:k]
    dcg = sum(1.0 / math.log2(i + 2) for i, hit in enumerate(window) if hit)
    ideal_hits = min(sum(relevance), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg else 0.0


@dataclass
class Accumulator:
    """Collects per-query relevance vectors and averages at the end.

    Reported at several cutoffs on purpose. Part-level ground truth makes
    recall@10 easy -- six parts, hundreds of nodes each, so merely touching the
    right regulation somewhere in ten results clears the bar and the metric
    saturates near the top. recall@1 asks the question that actually matters for
    a decision-support tool: does the system *lead* with the right regulation.
    """

    k: int = 10
    cutoffs: tuple[int, ...] = (1, 3, 10)
    _recall: dict[int, list[float]] = field(default_factory=dict)
    _precision: list[float] = field(default_factory=list)
    _mrr: list[float] = field(default_factory=list)
    _ndcg: list[float] = field(default_factory=list)
    _latency: list[float] = field(default_factory=list)

    def add(self, relevance: list[bool], latency_ms: float = 0.0) -> None:
        for cutoff in self.cutoffs:
            self._recall.setdefault(cutoff, []).append(recall_at_k(relevance, cutoff))
        self._precision.append(precision_at_k(relevance, self.k))
        self._mrr.append(reciprocal_rank(relevance))
        self._ndcg.append(ndcg_at_k(relevance, self.k))
        self._latency.append(latency_ms)

    def __len__(self) -> int:
        return len(self._mrr)

    @staticmethod
    def _mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    @staticmethod
    def _p95(values: list[float]) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        return ordered[min(int(len(ordered) * 0.95), len(ordered) - 1)]

    def summary(self) -> dict[str, float]:
        out = {
            f"recall@{cutoff}": self._mean(values)
            for cutoff, values in sorted(self._recall.items())
        }
        out.update(
            {
                f"precision@{self.k}": self._mean(self._precision),
                f"ndcg@{self.k}": self._mean(self._ndcg),
                "mrr": self._mean(self._mrr),
                "queries": float(len(self._mrr)),
                "p50_ms": self._mean(self._latency),
                "p95_ms": self._p95(self._latency),
            }
        )
        return out
