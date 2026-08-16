"""Reciprocal rank fusion.

    score(d) = sum over rankings of  1 / (k + rank(d))

RRF replaces the linear score blend used in the predecessor project. BM25 scores
are unbounded sums of IDF terms while cosine similarity is confined to [-1, 1],
so a weighted sum of the two needs per-corpus tuning and drifts the moment the
term distribution shifts. RRF reads only positions, so it needs no tuning and
one retriever's score inflation cannot swamp the other.

k = 60 is the value from the original TREC work. It damps the top of each list
just enough that a single retriever's confident-but-wrong first result does not
dominate a document that both retrievers ranked respectably.
"""

from __future__ import annotations

from collections import defaultdict

K = 60


def rrf(
    rankings: list[list[tuple[str, float]]],
    *,
    k: int = K,
    weights: list[float] | None = None,
    limit: int = 50,
) -> list[tuple[str, float]]:
    if weights is None:
        weights = [1.0] * len(rankings)

    fused: dict[str, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights):
        for position, (node_id, _) in enumerate(ranking, start=1):
            fused[node_id] += weight / (k + position)

    ordered = sorted(fused.items(), key=lambda pair: -pair[1])
    return ordered[:limit]
