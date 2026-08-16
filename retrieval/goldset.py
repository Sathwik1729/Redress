"""Derive retrieval ground truth from CFPB's own complaint labels.

Hand-annotating query->passage relevance is the usual blocker for evaluating a
domain RAG system. Here it is avoidable: the CFPB assigns every complaint a
`product` during intake, and which CFR part governs a product is a matter of
statute, not judgement. A retrieved node counts as relevant when its part is one
of the governing parts for that complaint's product.

Two honest caveats, both reported by the eval CLI rather than buried:

  1. This is *part-level* relevance. It cannot tell a well-targeted paragraph
     from a badly-targeted one inside the right regulation, so absolute numbers
     read higher than a passage-level benchmark would give. It is still a real,
     reproducible benchmark over thousands of queries, and it is directionally
     valid for comparing configurations -- which is what an ablation needs.
  2. Products with no confident mapping are excluded outright rather than
     assigned a plausible-looking part. A wrong label is worse than no label,
     because it quietly penalises whichever retriever is behaving correctly.
"""

from __future__ import annotations

PRODUCT_TO_PARTS: dict[str, set[str]] = {
    # Reg V -- Fair Credit Reporting. The taxonomy was renamed mid-2023 and both
    # spellings are live in the data.
    "Credit reporting or other personal consumer reports": {"1022"},
    "Credit reporting, credit repair services, or other personal consumer reports": {"1022"},
    # Reg F -- Debt Collection Practices
    "Debt collection": {"1006"},
    # Reg Z -- Truth in Lending
    "Credit card": {"1026"},
    "Student loan": {"1026"},
    "Vehicle loan or lease": {"1026"},
    "Payday loan, title loan, personal loan, or advance loan": {"1026"},
    # Reg E -- Electronic Fund Transfers
    "Checking or savings account": {"1005"},
    "Prepaid card": {"1005"},
    "Money transfer, virtual currency, or money service": {"1005"},
    # Mortgage servicing straddles RESPA and TILA
    "Mortgage": {"1024", "1026"},
}

# Debt settlement and credit counselling have no single governing part among the
# six indexed. Excluded rather than guessed.
UNMAPPED: set[str] = {"Debt or credit management"}


def parts_for(product: str | None) -> set[str] | None:
    """Governing parts, or None when the product has no confident mapping."""
    if not product:
        return None
    return PRODUCT_TO_PARTS.get(product)


def is_relevant(product: str | None, part: str | None) -> bool:
    governing = parts_for(product)
    return bool(governing and part in governing)


def usable(rows: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """Split queries into evaluable and excluded, with reasons."""
    keep, dropped = [], {}
    for row in rows:
        if parts_for(row.get("product")) is None:
            reason = row.get("product") or "missing product"
            dropped[reason] = dropped.get(reason, 0) + 1
        else:
            keep.append(row)
    return keep, dropped
