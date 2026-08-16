"""Run order and degradation.

Extractor, mapper, harm and pattern are independent and run first. Dissent needs
something to argue with, so it runs after them. The synthesiser runs last and is
told explicitly which inputs are missing.

Degradation is the design commitment here. Any agent may fail; when one does,
its section is marked unavailable, the synthesiser is told, and confidence drops.
Nothing is fabricated to fill a hole -- which is precisely the failure the
predecessor project shipped, where a dead LLM call fell back to a hardcoded
paragraph asserting facts about a specific case.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from retrieval.pipeline import Config, Retriever

from . import agents
from .ledger import Entry, Ledger
from .pattern import PatternAnalyst

# Retrieval feeds the mapper. The part filter is on: Phase 3 measured it worth
# +27.9 points of R@1, and a mapper can only cite what retrieval hands it.
RETRIEVAL = Config(
    "council", "council retrieval",
    use_bm25=True, use_vector=True, use_filter=True, top_k=12,
)

# Confidence is reduced per failed input and per unit of dissent strength.
FAILURE_PENALTY = 0.15
DISSENT_PENALTY = 0.25


@dataclass
class CouncilRun:
    complaint_id: str
    narrative: str
    company: str | None
    facts: dict[str, Any] = field(default_factory=dict)
    claims: list[dict] = field(default_factory=list)
    harm: dict[str, Any] = field(default_factory=dict)
    pattern: Any = None
    objections: list[dict] = field(default_factory=list)
    synthesis: dict[str, Any] = field(default_factory=dict)
    unavailable: list[str] = field(default_factory=list)
    ledger: Ledger | None = None
    candidates: list[tuple[str, str]] = field(default_factory=list)

    @property
    def degraded(self) -> bool:
        return bool(self.unavailable)


def run_council(
    *,
    complaint_id: str,
    narrative: str,
    company: str | None,
    llm,
    corpus,
    retriever: Retriever,
    pattern_analyst: PatternAnalyst | None = None,
) -> CouncilRun:
    ledger = Ledger(model=getattr(llm, "model", "unknown"))
    run = CouncilRun(complaint_id=complaint_id, narrative=narrative,
                     company=company, ledger=ledger)

    # ---- independent stage -------------------------------------------------
    extracted = agents.extractor(llm, ledger, narrative)
    if extracted.ok:
        run.facts = extracted.data
    else:
        run.unavailable.append("extractor")

    node_ids, _ = retriever.retrieve(narrative, RETRIEVAL)
    run.candidates = [
        (nid, corpus.by_id[nid].text) for nid in node_ids if nid in corpus.by_id
    ]

    mapped = agents.mapper(llm, ledger, narrative, run.candidates)
    run.claims = agents.resolve_claims(mapped, run.candidates, corpus, ledger)
    if not mapped.ok:
        run.unavailable.append("regulation mapper")

    harmed = agents.harm(llm, ledger, narrative)
    if harmed.ok:
        run.harm = harmed.data
    else:
        run.unavailable.append("harm assessor")

    if pattern_analyst is not None:
        with ledger.timer() as timer:
            run.pattern = pattern_analyst.analyse(narrative, company)
        ledger.record(Entry(agent="pattern", status="ok",
                            latency_ms=timer.elapsed_ms,
                            note="deterministic, no model call"))
    else:
        ledger.record(Entry(agent="pattern", status="skipped"))
        run.unavailable.append("pattern analyst")

    # ---- adversarial stage -------------------------------------------------
    dissented = agents.dissent(llm, ledger, narrative, run.claims, run.harm)
    if dissented.ok:
        run.objections = dissented.data.get("objections", [])
        run.facts.setdefault(
            "strongest_reason_to_close",
            dissented.data.get("strongest_reason_to_close", ""),
        )
    else:
        run.unavailable.append("dissent")

    # ---- synthesis ---------------------------------------------------------
    pattern_view = (
        {
            "similar_count": run.pattern.company_total,
            "untimely_rate": run.pattern.untimely_rate,
            "relief_rate": run.pattern.relief_rate,
        }
        if run.pattern
        else {}
    )
    final = agents.synthesise(
        llm, ledger, narrative, run.facts, run.claims, run.harm,
        run.objections, pattern_view, run.unavailable,
    )
    if final.ok:
        run.synthesis = final.data
        run.synthesis["confidence"] = _adjust_confidence(
            final.data.get("confidence", 0.5), run.unavailable, run.objections
        )
    else:
        run.unavailable.append("synthesis")

    return run


def _adjust_confidence(
    stated: float, unavailable: list[str], objections: list[dict]
) -> float:
    """Confidence is not left to the model alone.

    A model that has been told an input is missing still tends to report the
    confidence it would have had anyway, so the penalty is applied in code:
    every unavailable input and the strongest surviving objection both pull it
    down. A recommendation that survived a real attack is worth more than one
    that was never tested, and the number should say so.
    """
    value = float(stated)
    value -= FAILURE_PENALTY * len(unavailable)
    if objections:
        strongest = max(float(o.get("strength", 0.5)) for o in objections)
        value -= DISSENT_PENALTY * strongest
    return round(max(0.05, min(0.95, value)), 2)
