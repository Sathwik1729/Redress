"""Retrieval layer tests.

The metric and fusion tests matter more than they look: an off-by-one in a
cutoff or a fusion that silently drops a ranking produces an ablation table that
is entirely plausible and entirely wrong, and nothing downstream would catch it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval import goldset  # noqa: E402
from retrieval.bm25 import BM25, tokenize  # noqa: E402
from retrieval.corpus import Corpus, Doc  # noqa: E402
from retrieval.fuse import rrf  # noqa: E402
from retrieval.llm import rerank  # noqa: E402
from retrieval.metrics import (  # noqa: E402
    Accumulator,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def make_corpus() -> Corpus:
    rows = [
        ("1006.6(b)(1)", "1006", "a debt collector must not communicate at an "
                                 "unusual time or place or at the consumer's "
                                 "place of employment"),
        ("1006.14(b)", "1006", "repeated or continuous telephone calls intended "
                               "to harass oppress or abuse any person"),
        ("1026.13(a)", "1026", "billing error resolution for open-end credit "
                               "under section 1026.13"),
        ("1005.11(b)", "1005", "error resolution notice for electronic fund "
                               "transfers must be provided within sixty days"),
        ("1022.43(a)", "1022", "consumer disputes about the accuracy of "
                               "information in a consumer report"),
    ]
    return Corpus([
        Doc(node_id=n, part=p, section=n.split("(")[0], citation=f"12 CFR § {n}",
            heading="", body=t, node_type="rule", text=t, interprets=None)
        for n, p, t in rows
    ])


# ---------------------------------------------------------------- tokenizer


def test_stopwords_removed():
    assert "the" not in tokenize("the debt collector")
    assert "debt" in tokenize("the debt collector")


def test_citation_numerals_survive_tokenization():
    """'1026.13' must stay one token: splitting on the period destroys the
    single highest-signal term a citation query can contain."""
    assert "1026.13" in tokenize("see section 1026.13 for billing errors")


# ---------------------------------------------------------------- bm25


def test_bm25_ranks_the_topical_document_first():
    bm25 = BM25(make_corpus())
    top = bm25.search("collector kept calling my workplace to harass me", k=3)
    assert top
    assert top[0][0] in ("1006.6(b)(1)", "1006.14(b)")


def test_bm25_exact_citation_lookup():
    bm25 = BM25(make_corpus())
    assert bm25.search("1026.13", k=1)[0][0] == "1026.13(a)"


def test_bm25_returns_nothing_for_out_of_vocabulary_query():
    assert BM25(make_corpus()).search("zzzz qqqq", k=5) == []


# ---------------------------------------------------------------- fusion


def test_rrf_rewards_agreement_between_rankings():
    """A document ranked 2nd by both retrievers should beat one ranked 1st by
    only one of them -- that is the entire point of fusion."""
    a = [("x", 9.0), ("agreed", 8.0), ("p", 1.0)]
    b = [("y", 0.9), ("agreed", 0.8), ("q", 0.1)]
    fused = rrf([a, b])
    assert fused[0][0] == "agreed"


def test_rrf_is_immune_to_score_scale():
    """BM25 scores are unbounded and cosine is in [-1,1]. Inflating one
    retriever's scores must not change the fused order."""
    a = [("p", 1.0), ("q", 0.9)]
    b = [("q", 0.5), ("p", 0.4)]
    inflated = [("p", 10_000.0), ("q", 9_000.0)]
    assert [d for d, _ in rrf([a, b])] == [d for d, _ in rrf([inflated, b])]


def test_rrf_weights_shift_the_result():
    a = [("p", 1.0), ("q", 0.9)]
    b = [("q", 1.0), ("p", 0.9)]
    assert rrf([a, b], weights=[1.0, 0.1])[0][0] == "p"
    assert rrf([a, b], weights=[0.1, 1.0])[0][0] == "q"


def test_rrf_keeps_every_candidate_within_the_limit():
    a = [("p", 1.0), ("q", 0.5)]
    b = [("r", 1.0)]
    assert {d for d, _ in rrf([a, b])} == {"p", "q", "r"}


# ---------------------------------------------------------------- metrics


@pytest.mark.parametrize(
    "relevance,k,expected",
    [([True, False, False], 1, 1.0),
     ([False, True, False], 1, 0.0),
     ([False, True, False], 3, 1.0),
     ([False, False, False], 10, 0.0)],
)
def test_recall_at_k(relevance, k, expected):
    assert recall_at_k(relevance, k) == expected


def test_precision_at_k():
    assert precision_at_k([True, True, False, False], 4) == 0.5


def test_reciprocal_rank_uses_first_hit():
    assert reciprocal_rank([False, True, True]) == pytest.approx(0.5)
    assert reciprocal_rank([False, False]) == 0.0


def test_ndcg_rewards_earlier_hits():
    early = ndcg_at_k([True, False, False, False], 4)
    late = ndcg_at_k([False, False, False, True], 4)
    assert early == 1.0
    assert late < early


def test_accumulator_reports_every_cutoff():
    acc = Accumulator(k=10)
    acc.add([False, True] + [False] * 8, latency_ms=5.0)
    summary = acc.summary()
    assert summary["recall@1"] == 0.0
    assert summary["recall@3"] == 1.0
    assert summary["recall@10"] == 1.0
    assert summary["queries"] == 1.0


# ---------------------------------------------------------------- gold set


def test_product_maps_to_governing_part():
    assert goldset.is_relevant("Debt collection", "1006")
    assert not goldset.is_relevant("Debt collection", "1026")


def test_mortgage_spans_two_parts():
    assert goldset.is_relevant("Mortgage", "1024")
    assert goldset.is_relevant("Mortgage", "1026")


def test_both_credit_reporting_labels_map_to_reg_v():
    for label in (
        "Credit reporting or other personal consumer reports",
        "Credit reporting, credit repair services, or other personal consumer reports",
    ):
        assert goldset.parts_for(label) == {"1022"}


def test_unmapped_product_is_excluded_not_guessed():
    """A wrong gold label silently penalises the retriever that is behaving
    correctly, so products with no confident mapping are dropped instead."""
    assert goldset.parts_for("Debt or credit management") is None
    kept, dropped = goldset.usable(
        [{"product": "Debt collection"}, {"product": "Debt or credit management"}]
    )
    assert len(kept) == 1
    assert dropped == {"Debt or credit management": 1}


# ---------------------------------------------------------------- rerank


class FakeLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.cache: dict[str, str] = {}

    def generate(self, prompt: str, max_tokens: int = 0) -> str:
        return self.response


def test_rerank_applies_the_returned_order():
    candidates = [("a", "x"), ("b", "y"), ("c", "z"), ("d", "w")]
    assert rerank(FakeLLM("3, 1"), "narrative", candidates, keep=2)[:2] == ["c", "a"]


def test_rerank_never_drops_candidates():
    """Omitted candidates are appended in original order, so a model returning
    junk degrades to the input ranking rather than to an empty result."""
    candidates = [("a", "x"), ("b", "y"), ("c", "z"), ("d", "w")]
    assert set(rerank(FakeLLM("2"), "n", candidates, keep=2)) == {"a", "b", "c", "d"}


def test_rerank_ignores_out_of_range_indices():
    candidates = [("a", "x"), ("b", "y"), ("c", "z")]
    result = rerank(FakeLLM("99, 2, 0"), "n", candidates, keep=2)
    assert result[0] == "b"
    assert set(result) == {"a", "b", "c"}


# ---------------------------------------------------------------- part filter


def test_bm25_hard_filter_excludes_other_parts():
    bm25 = BM25(make_corpus())
    results = bm25.search("error resolution", k=5, allowed_parts=frozenset({"1005"}))
    assert results
    assert all(make_corpus().by_id[n].part == "1005" for n, _ in results)


def test_bm25_soft_filter_keeps_other_parts_reachable():
    """The contract for a soft filter is *reachability*, not exclusion.

    A strongly-matching out-of-part document is allowed to win -- that is what
    makes the filter degrade gracefully when the classifier is wrong. What must
    hold is that out-of-part documents survive at all (unlike a hard filter) and
    that a sufficient penalty promotes the allowed part above them.
    """
    cp = make_corpus()
    bm25 = BM25(cp)
    allowed = frozenset({"1005"})

    hard = bm25.search("billing error", k=5, allowed_parts=allowed, boost=0.0)
    assert {cp.by_id[n].part for n, _ in hard} == {"1005"}

    # "billing error" matches the Reg Z node far more strongly than the Reg E
    # one, so a mild penalty leaves it on top -- correctly.
    mild = bm25.search("billing error", k=5, allowed_parts=allowed, boost=0.5)
    assert any(cp.by_id[n].part != "1005" for n, _ in mild)

    # A heavier penalty flips the order while still keeping the outsider.
    heavy = bm25.search("billing error", k=5, allowed_parts=allowed, boost=0.05)
    assert cp.by_id[heavy[0][0]].part == "1005"
    assert any(cp.by_id[n].part != "1005" for n, _ in heavy)


def test_vector_hard_filter_uses_negative_infinity_not_zero():
    """Cosine similarity can be negative, so excluded documents must be pushed
    below genuine negatives rather than zeroed -- zeroing would rank an excluded
    document above a legitimately dissimilar allowed one."""
    import numpy as np

    from retrieval.vector import VectorIndex

    cp = make_corpus()

    class StubEmbedder:
        model = "stub"

        def embed(self, texts, **kwargs):
            # Orthogonal-ish vectors; one doc deliberately anti-correlated.
            out = []
            for i, _ in enumerate(texts):
                vec = np.zeros(4, dtype=np.float32)
                vec[i % 4] = -1.0 if i == 0 else 1.0
                out.append(vec)
            return np.vstack(out)

    index = VectorIndex(cp, StubEmbedder())
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    allowed = frozenset({"1006"})
    results = index.search_vector(query, k=5, allowed_parts=allowed)
    assert results
    assert all(cp.by_id[n].part in allowed for n, _ in results)


def test_filter_config_defaults_to_dev_tuned_coverage():
    from retrieval.pipeline import ABLATION

    filtered = [c for c in ABLATION if c.use_filter]
    assert filtered
    assert all(c.filter_coverage == 0.65 for c in filtered)
