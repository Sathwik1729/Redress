"""The council.

Five LLM agents and one deterministic one, each returning schema-validated JSON
and each recording its own tokens, latency, and failures.

The citation gate is the load-bearing idea. The Regulation Mapper never writes a
citation string: it selects from a numbered list of candidates that retrieval
actually returned, and the renderer resolves those selections against corpus
rows. A provision the model invents has no row to resolve to, so it cannot reach
the page. Hallucination becomes a lookup failure -- countable, and counted.

Free-text citations are still parsed when a model volunteers one, purely so the
rejection rate is measurable rather than assumed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .ledger import Entry, Ledger
from .schema import Field, Spec, ValidationError, describe, validate

# --------------------------------------------------------------------- specs

EXTRACTOR = Spec("extractor", [
    Field("institution", "str", required=False, default=""),
    Field("what_happened", "str"),
    Field("dates", "list", required=False, default=[], max_items=6),
    Field("amounts", "list", required=False, default=[], max_items=6),
    Field("contact_attempts", "str", required=False, default=""),
    Field("missing_facts", "list", required=False, default=[], max_items=6),
    Field("completeness", "num", low=0.0, high=1.0),
])

MAPPER = Spec("mapper", [
    Field("claims", "list", max_items=6, item_fields=[
        Field("claim", "str"),
        Field("candidate", "num", required=False, default=None),
        Field("citation", "str", required=False, default=""),
        Field("confidence", "num", required=False, default=0.5, low=0.0, high=1.0),
    ]),
])

HARM = Spec("harm", [
    Field("severity", "num", low=1, high=5),
    Field("urgency", "num", low=1, high=5),
    Field("financial_exposure", "str", required=False, default=""),
    Field("vulnerability_signals", "list", required=False, default=[], max_items=4),
    Field("justification", "str"),
])

DISSENT = Spec("dissent", [
    Field("objections", "list", max_items=4, item_fields=[
        Field("objection", "str"),
        Field("strength", "num", required=False, default=0.5, low=0.0, high=1.0),
    ]),
    Field("strongest_reason_to_close", "str", required=False, default=""),
])

SYNTHESIS = Spec("synthesis", [
    # The forecast: what the institution will actually do. Scored against CFPB's
    # own company_response label.
    Field("predicted_outcome", "str"),
    Field("relief_likelihood", "num", low=0.0, high=1.0),
    # The recommendation: what the analyst should do. Useful, but normative and
    # therefore not scoreable -- kept separate so the two are never conflated.
    Field("disposition", "str"),
    Field("rationale", "str"),
    Field("confidence", "num", low=0.0, high=1.0),
    Field("next_actions", "list", required=False, default=[], max_items=5),
    Field("would_change_my_mind", "str", required=False, default=""),
])

OUTCOMES = ("relief", "explanation")

DISPOSITIONS = (
    "route to institution",
    "refer to regulator",
    "request more information",
    "close with explanation",
)


@dataclass
class AgentResult:
    name: str
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def _run_llm_agent(
    llm,
    ledger: Ledger,
    name: str,
    prompt: str,
    spec: Spec,
    *,
    max_tokens: int = 400,
    retries: int = 1,
) -> AgentResult:
    """One agent turn: generate, validate, retry once with the error attached.

    A second failure is a failure. Nothing is invented to fill the hole -- the
    orchestrator and the renderer are built to carry a missing section.
    """
    attempt, last_error, current = 0, None, prompt
    timer = ledger.timer()

    with timer:
        while attempt <= retries:
            attempt += 1
            try:
                raw = llm.generate(current, max_tokens=max_tokens)
            except Exception as exc:                      # transport failure
                last_error = f"{type(exc).__name__}: {exc}"
                break
            try:
                data = validate(raw, spec)
                ledger.record(Entry(
                    agent=name, status="ok", latency_ms=timer.elapsed_ms,
                    tokens_in=len(current) // 4, tokens_out=len(raw) // 4,
                    attempts=attempt,
                ))
                return AgentResult(name=name, ok=True, data=data)
            except ValidationError as exc:
                last_error = str(exc)
                current = (
                    f"{prompt}\n\nYour previous reply was rejected: {last_error}.\n"
                    f"Reply with ONLY this JSON shape and nothing else:\n{describe(spec)}"
                )

    ledger.record(Entry(
        agent=name, status="failed", latency_ms=timer.elapsed_ms,
        tokens_in=len(prompt) // 4, attempts=attempt, error=last_error,
    ))
    return AgentResult(name=name, ok=False, error=last_error)


# ----------------------------------------------------------------- extractor

def extractor(llm, ledger, narrative: str) -> AgentResult:
    prompt = (
        "You extract facts from a consumer finance complaint. Do not interpret "
        "or judge; only record what the complaint states.\n\n"
        f"Complaint:\n{narrative[:2500]}\n\n"
        "'completeness' is how much of what an investigator needs is present, "
        "0 to 1. 'missing_facts' names what an investigator would still have to "
        "ask for.\n"
        f"Reply with ONLY this JSON:\n{describe(EXTRACTOR)}"
    )
    return _run_llm_agent(llm, ledger, "extractor", prompt, EXTRACTOR, max_tokens=420)


# ------------------------------------------------------------ regulation map

def mapper(llm, ledger, narrative: str, candidates: list[tuple[str, str]]) -> AgentResult:
    """`candidates` is [(node_id, text)] from retrieval, presented numbered."""
    if not candidates:
        ledger.record(Entry(agent="mapper", status="skipped",
                            note="retrieval returned no candidates"))
        return AgentResult(name="mapper", ok=False, error="no candidates")

    listing = "\n".join(
        f"[{i}] {text[:300]}" for i, (_, text) in enumerate(candidates, start=1)
    )
    prompt = (
        "You map a consumer complaint to the federal regulations it implicates.\n\n"
        f"Complaint:\n{narrative[:1800]}\n\n"
        f"Candidate provisions:\n{listing}\n\n"
        "For each claim you make, set 'candidate' to the number of the provision "
        "that supports it. Use ONLY numbers from the list above. If nothing in "
        "the list supports a claim, do not make that claim.\n"
        f"Reply with ONLY this JSON:\n{describe(MAPPER)}"
    )
    return _run_llm_agent(llm, ledger, "mapper", prompt, MAPPER, max_tokens=620)


def resolve_claims(
    result: AgentResult,
    candidates: list[tuple[str, str]],
    corpus,
    ledger: Ledger,
) -> list[dict[str, Any]]:
    """Bind each claim to a real corpus row, or drop it.

    This is the gate. A claim survives only if it resolves to a node that exists,
    by candidate index or by a citation string that matches a row. Everything
    else is counted as rejected and never rendered.
    """
    if not result.ok:
        return []

    by_citation = {doc.citation.replace(" ", ""): doc.node_id for doc in corpus.docs}
    resolved: list[dict[str, Any]] = []

    for claim in result.data.get("claims", []):
        node_id = None

        index = claim.get("candidate")
        if index is not None:
            position = int(index) - 1
            if 0 <= position < len(candidates):
                node_id = candidates[position][0]

        if node_id is None and claim.get("citation"):
            key = str(claim["citation"]).replace(" ", "")
            node_id = by_citation.get(key)
            if node_id is None:
                # Also accept a bare node id such as "1006.14(b)(2)(i)".
                bare = re.sub(r"^12CFR§?", "", key)
                if bare in corpus.by_id:
                    node_id = bare

        if node_id is None or node_id not in corpus.by_id:
            ledger.rejected_citations += 1
            continue

        ledger.accepted_citations += 1
        doc = corpus.by_id[node_id]
        resolved.append({
            "claim": claim["claim"],
            "node_id": node_id,
            "citation": doc.citation,
            "heading": doc.heading or doc.section_heading if hasattr(doc, "section_heading") else doc.heading,
            "body": doc.body,
            "node_type": doc.node_type,
            "confidence": claim.get("confidence", 0.5),
        })

    return resolved


# ---------------------------------------------------------------------- harm

def harm(llm, ledger, narrative: str) -> AgentResult:
    prompt = (
        "You assess the harm described in a consumer finance complaint.\n\n"
        f"Complaint:\n{narrative[:2000]}\n\n"
        "'severity' and 'urgency' are 1 to 5. 'justification' must quote or "
        "paraphrase the part of the complaint that supports your rating.\n"
        f"Reply with ONLY this JSON:\n{describe(HARM)}"
    )
    return _run_llm_agent(llm, ledger, "harm", prompt, HARM, max_tokens=330)


# ------------------------------------------------------------------- dissent

def dissent(llm, ledger, narrative: str, claims: list[dict], harm_data: dict) -> AgentResult:
    """Argues against the emerging conclusion.

    A council whose members all read the same evidence and all try to be helpful
    converges and reports high confidence. This agent's only instruction is to
    defeat the case, which is cheap and does two useful things: it lowers
    confidence when the objection is strong, and it hands the analyst -- who is
    accountable for the decision -- the counterargument.
    """
    claim_text = "\n".join(f"- {c['claim']} ({c['citation']})" for c in claims[:5]) or "- none"
    prompt = (
        "You are the dissenting member of a complaint review panel. Your job is "
        "to argue AGAINST acting on this complaint. Consider: the conduct may be "
        "lawful, the cited provisions may not apply, the facts may be too thin, "
        "or the consumer may have misread a disclosure.\n\n"
        f"Complaint:\n{narrative[:1500]}\n\n"
        f"Claims the panel has made:\n{claim_text}\n\n"
        f"Severity rated {harm_data.get('severity', '?')}/5.\n\n"
        "'strength' is how much each objection should reduce confidence, 0 to 1.\n"
        f"Reply with ONLY this JSON:\n{describe(DISSENT)}"
    )
    return _run_llm_agent(llm, ledger, "dissent", prompt, DISSENT, max_tokens=560)


# ----------------------------------------------------------------- synthesis

def synthesise(
    llm, ledger, narrative: str, facts: dict, claims: list[dict],
    harm_data: dict, objections: list[dict], pattern: dict, missing: list[str],
) -> AgentResult:
    claim_text = "\n".join(f"- {c['claim']} ({c['citation']})" for c in claims[:5]) or "- none established"
    objection_text = "\n".join(f"- {o['objection']}" for o in objections[:4]) or "- none raised"
    gap_text = (
        f"\nUNAVAILABLE INPUTS: {', '.join(missing)}. Lower your confidence "
        f"accordingly and do not speculate about what they would have said.\n"
        if missing else ""
    )
    prior = pattern.get("relief_rate")
    prior_text = (
        f"Historically, {prior} of complaints about this product end in relief.\n"
        if prior else ""
    )
    prompt = (
        "You are the chair of a consumer complaint review panel. This is "
        "decision support for a human analyst, not a verdict, and not legal "
        "advice.\n\n"
        f"Complaint:\n{narrative[:1400]}\n\n"
        f"Established claims:\n{claim_text}\n\n"
        f"Dissenting objections:\n{objection_text}\n\n"
        f"Severity {harm_data.get('severity', '?')}/5, urgency {harm_data.get('urgency', '?')}/5.\n"
        f"Similar prior complaints against this institution: {pattern.get('similar_count', 0)}"
        f" (untimely response rate {pattern.get('untimely_rate', 'n/a')}).\n"
        f"{prior_text}{gap_text}\n"
        "Two separate judgements:\n"
        "1. 'predicted_outcome' — FORECAST what the institution will actually "
        "do about this complaint. 'relief' means they will give money back, "
        "correct a record, or otherwise remediate. 'explanation' means they will "
        "respond that no action is warranted. Most complaints end in "
        "'explanation'; predict 'relief' only when the complaint describes a "
        "concrete, verifiable error the institution would have to fix.\n"
        "   'relief_likelihood' is your probability of relief, 0 to 1.\n"
        f"2. 'disposition' — RECOMMEND what the analyst should do, exactly one "
        f"of: {', '.join(DISPOSITIONS)}.\n\n"
        "'would_change_my_mind' states what new fact would change the forecast.\n"
        f"Reply with ONLY this JSON:\n{describe(SYNTHESIS)}"
    )
    result = _run_llm_agent(llm, ledger, "synthesis", prompt, SYNTHESIS, max_tokens=520)

    if result.ok:
        raw_outcome = str(result.data.get("predicted_outcome", "")).lower()
        result.data["predicted_outcome"] = (
            "relief" if "relief" in raw_outcome else "explanation"
        )

        # Snap a near-miss disposition onto the allowed set; refuse the rest.
        raw = result.data["disposition"].lower().strip()
        match = next((d for d in DISPOSITIONS if d in raw or raw in d), None)
        if match is None:
            match = next(
                (d for d in DISPOSITIONS
                 if len(set(d.split()) & set(raw.split())) >= 2), None
            )
        result.data["disposition"] = match or "request more information"
        result.data["disposition_coerced"] = match is None
    return result
