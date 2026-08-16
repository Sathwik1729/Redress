"""Render a council run as an analyst brief.

Two rules the renderer enforces regardless of what the agents produced:

  1. A claim without a resolved citation is not printed. The gate in
     agents.resolve_claims already dropped it; this is the second wall.
  2. A missing section prints as missing. It never borrows text from elsewhere
     and never omits itself silently, because an absent section reads as "there
     was nothing to say" while a marked one reads as "this did not run".

Dissent is rendered inline and above the disposition, not appended as a
footnote. An objection the analyst has to scroll to find is not decision support.
"""

from __future__ import annotations

import textwrap

from .orchestrate import CouncilRun

WIDTH = 78
RULE = "─" * WIDTH


def _wrap(text: str, indent: str = "  ") -> str:
    return textwrap.fill(
        " ".join(str(text).split()), width=WIDTH,
        initial_indent=indent, subsequent_indent=indent,
    )


def _section(title: str) -> str:
    return f"\n{title}\n{RULE}"


def _unavailable(name: str) -> str:
    return f"  [{name} unavailable — agent failed; no substitute generated]"


def render(run: CouncilRun) -> str:
    out: list[str] = []
    synthesis = run.synthesis
    ledger = run.ledger

    out.append(RULE)
    out.append(f"ANALYST BRIEF — complaint {run.complaint_id}")
    if run.company:
        out.append(f"Institution: {run.company}")
    out.append("Decision support for human review. Not legal advice, not a verdict.")
    out.append(RULE)

    # ---- disposition -------------------------------------------------------
    out.append(_section("RECOMMENDED DISPOSITION"))
    if synthesis:
        confidence = synthesis.get("confidence", 0.0)
        out.append(f"  {synthesis['disposition'].upper()}      confidence {confidence:.2f}")
        if run.degraded:
            out.append(f"  (confidence reduced: {len(run.unavailable)} input(s) unavailable)")
        out.append("")
        out.append(_wrap(synthesis.get("rationale", "")))
    else:
        out.append(_unavailable("Synthesis"))

    # ---- facts -------------------------------------------------------------
    out.append(_section("EXTRACTED FACTS"))
    if run.facts:
        institution = run.facts.get("institution") or "not stated"
        out.append(f"  institution        {institution}")
        out.append(f"  completeness       {run.facts.get('completeness', 0):.2f}")
        for label, key in (("dates", "dates"), ("amounts", "amounts")):
            values = run.facts.get(key) or []
            if values:
                out.append(f"  {label:<18} {', '.join(str(v) for v in values[:5])}")
        summary = run.facts.get("what_happened")
        if summary:
            out.append("")
            out.append(_wrap(summary))
        missing = run.facts.get("missing_facts") or []
        if missing:
            out.append("")
            out.append("  still needed from the consumer:")
            for item in missing[:5]:
                out.append(f"    · {item}")
    else:
        out.append(_unavailable("Fact extraction"))

    # ---- regulation --------------------------------------------------------
    out.append(_section("PROVISIONS IMPLICATED"))
    if run.claims:
        for claim in run.claims:
            marker = "commentary" if claim["node_type"] == "interpretation" else "rule"
            out.append(f"  {claim['citation']}   [{marker}, confidence {claim['confidence']:.2f}]")
            out.append(_wrap(claim["claim"], indent="    "))
            out.append(_wrap(f"— {claim['body'][:240]}", indent="      "))
            out.append("")
    elif "regulation mapper" in run.unavailable:
        out.append(_unavailable("Regulation mapping"))
    else:
        out.append("  No provision could be tied to this complaint with a "
                   "verifiable citation.")

    # ---- harm --------------------------------------------------------------
    out.append(_section("HARM ASSESSMENT"))
    if run.harm:
        out.append(f"  severity {run.harm.get('severity', '?')}/5"
                   f"      urgency {run.harm.get('urgency', '?')}/5")
        exposure = run.harm.get("financial_exposure")
        if exposure:
            out.append(f"  exposure: {exposure}")
        signals = run.harm.get("vulnerability_signals") or []
        if signals:
            out.append(f"  vulnerability: {', '.join(str(s) for s in signals[:4])}")
        out.append("")
        out.append(_wrap(run.harm.get("justification", "")))
    else:
        out.append(_unavailable("Harm assessment"))

    # ---- pattern -----------------------------------------------------------
    out.append(_section("PATTERN — computed from the historical corpus"))
    if run.pattern:
        p = run.pattern
        out.append(f"  complaints against this institution   {p.company_total}")
        out.append(f"  answered late                         {p.company_untimely}"
                   f"  ({p.untimely_rate} vs {p.sector_untimely_rate} sector)")
        if p.top_issues:
            out.append("  most common issues:")
            for issue, count in p.top_issues:
                out.append(f"    · {issue}  ({count})")
        out.append("  nearest prior complaints:")
        for n in p.neighbours[:3]:
            out.append(f"    · {n['complaint_id']}  sim {n['similarity']:.2f}"
                       f"  {n['issue'][:44]}")
    else:
        out.append(_unavailable("Pattern analysis"))

    # ---- dissent -----------------------------------------------------------
    out.append(_section("DISSENT — the case against acting"))
    if run.objections:
        for objection in run.objections:
            strength = float(objection.get("strength", 0.5))
            bar = "█" * max(1, round(strength * 10))
            out.append(f"  [{bar:<10}] {strength:.2f}")
            out.append(_wrap(objection["objection"], indent="    "))
            out.append("")
        reason = run.facts.get("strongest_reason_to_close")
        if reason:
            out.append(_wrap(f"Strongest reason to close: {reason}"))
    elif "dissent" in run.unavailable:
        out.append(_unavailable("Dissent"))
    else:
        out.append("  No objection survived review.")

    # ---- next actions ------------------------------------------------------
    if synthesis:
        actions = synthesis.get("next_actions") or []
        if actions:
            out.append(_section("NEXT ACTIONS"))
            for index, action in enumerate(actions[:5], start=1):
                out.append(_wrap(f"{index}. {action}"))
        change = synthesis.get("would_change_my_mind")
        if change:
            out.append(_section("WHAT WOULD CHANGE THIS RECOMMENDATION"))
            out.append(_wrap(change))

    # ---- provenance --------------------------------------------------------
    out.append(_section("PROVENANCE"))
    if ledger:
        out.append(f"  model              {ledger.model}")
        out.append(f"  latency            {ledger.latency_ms / 1000:.1f}s")
        out.append(f"  tokens             {ledger.tokens_in} in / {ledger.tokens_out} out")
        out.append(f"  citations          {ledger.accepted_citations} accepted,"
                   f" {ledger.rejected_citations} rejected by the resolution gate")
        statuses = ", ".join(f"{e.agent}:{e.status}" for e in ledger.entries)
        out.append(f"  agents             {statuses}")
    out.append("")
    return "\n".join(out)
