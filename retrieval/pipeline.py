"""Composable retrieval pipeline.

Every stage sits behind a flag so the ablation measures one change at a time.
The configurations in ABLATION are cumulative -- each row adds exactly one stage
to the row above it -- which is what makes the resulting table attributable: a
delta belongs to the stage that was switched on, not to a bundle of changes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .bm25 import BM25
from .corpus import Corpus
from .fuse import rrf
from .llm import LLM, expand, rerank
from .vector import VectorIndex


@dataclass(frozen=True)
class Config:
    name: str
    label: str
    use_bm25: bool = False
    use_vector: bool = False
    use_expansion: bool = False
    use_rerank: bool = False
    use_filter: bool = False
    filter_boost: float = 0.0     # 0 = hard filter, >0 = soft down-weight
    filter_coverage: float = 0.65  # tuned on dev; see retrieval/README.md
    candidates: int = 50          # per retriever, before fusion
    rerank_pool: int = 20         # candidates shown to the reranker
    top_k: int = 10               # final cut
    needs_llm: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "needs_llm", self.use_expansion or self.use_rerank
        )


ABLATION = [
    Config("bm25", "BM25 only", use_bm25=True),
    Config("vector", "Vector only", use_vector=True),
    Config("rrf", "RRF hybrid", use_bm25=True, use_vector=True),
    Config("rrf_filter_soft", "RRF + part filter (soft)",
           use_bm25=True, use_vector=True, use_filter=True, filter_boost=0.35),
    Config("rrf_filter_hard", "RRF + part filter (hard)",
           use_bm25=True, use_vector=True, use_filter=True, filter_boost=0.0),
    Config("rrf_expand", "RRF + expansion",
           use_bm25=True, use_vector=True, use_expansion=True),
    Config("rrf_expand_rerank", "RRF + expansion + rerank",
           use_bm25=True, use_vector=True, use_expansion=True, use_rerank=True),
]


class Retriever:
    def __init__(
        self,
        corpus: Corpus,
        bm25: BM25 | None = None,
        vectors: VectorIndex | None = None,
        llm: LLM | None = None,
        classifier=None,
    ) -> None:
        self.corpus = corpus
        self.bm25 = bm25
        self.vectors = vectors
        self.llm = llm
        self.classifier = classifier

    def _rank_one(
        self,
        query: str,
        config: Config,
        allowed: frozenset[str] | None = None,
    ) -> list[list[tuple[str, float]]]:
        rankings = []
        boost = config.filter_boost
        if config.use_bm25 and self.bm25 is not None:
            rankings.append(self.bm25.search(query, config.candidates, allowed, boost))
        if config.use_vector and self.vectors is not None:
            rankings.append(self.vectors.search(query, config.candidates, allowed, boost))
        return rankings

    def retrieve(self, narrative: str, config: Config) -> tuple[list[str], float]:
        started = time.perf_counter()

        allowed: frozenset[str] | None = None
        if config.use_filter and self.classifier is not None:
            prediction = self.classifier.predict(
                narrative, coverage=config.filter_coverage
            )
            allowed = frozenset(prediction.parts)

        queries = [narrative]
        if config.use_expansion and self.llm is not None:
            # The original narrative stays in the pool. Expansion adds register,
            # but the consumer's own wording sometimes contains the exact term
            # the regulation uses, and discarding it loses that.
            queries = [narrative] + expand(self.llm, narrative)

        rankings: list[list[tuple[str, float]]] = []
        weights: list[float] = []
        for index, query in enumerate(queries):
            # The verbatim narrative is weighted above its rewrites, so a bad
            # expansion degrades the ranking rather than replacing it.
            weight = 1.0 if index == 0 else 0.7
            for ranking in self._rank_one(query, config, allowed):
                rankings.append(ranking)
                weights.append(weight)

        if not rankings:
            return [], (time.perf_counter() - started) * 1000

        if len(rankings) == 1:
            fused = rankings[0][: max(config.top_k, config.rerank_pool)]
        else:
            fused = rrf(rankings, weights=weights,
                        limit=max(config.top_k, config.rerank_pool))

        if config.use_rerank and self.llm is not None:
            pool = [
                (node_id, self.corpus.by_id[node_id].text)
                for node_id, _ in fused[: config.rerank_pool]
                if node_id in self.corpus.by_id
            ]
            ordered = rerank(self.llm, narrative, pool, keep=config.top_k)
            tail = [nid for nid, _ in fused if nid not in set(ordered)]
            result = (ordered + tail)[: config.top_k]
        else:
            result = [node_id for node_id, _ in fused[: config.top_k]]

        return result, (time.perf_counter() - started) * 1000
