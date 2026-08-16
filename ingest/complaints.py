#!/usr/bin/env python3
"""Pull a stratified sample of CFPB complaint narratives.

    python complaints.py --per-product 300

The full database is 1.42 GB and ~3.8 M narratives; almost none of that is
needed. What matters is balance across products, because the eval set is
derived from the `product` label and an unbalanced sample would let a retriever
score well by being good at credit reporting alone -- which is over half of all
complaints by volume.

Splits are assigned by hashing `complaint_id`, so they are stable across runs
and re-samples. Nothing that tunes retrieval may look at `test`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"

# The twelve top-level product categories, as the CFPB labels them. Names are
# matched exactly against the API's own values.
PRODUCTS = [
    "Credit reporting or other personal consumer reports",
    "Debt collection",
    "Credit card",
    "Checking or savings account",
    "Mortgage",
    "Money transfer, virtual currency, or money service",
    "Student loan",
    "Vehicle loan or lease",
    "Payday loan, title loan, personal loan, or advance loan",
    "Prepaid card",
    "Debt or credit management",
    "Credit reporting, credit repair services, or other personal consumer reports",
]

SPLITS = (("train", 0.70), ("dev", 0.15), ("test", 0.15))


def assign_split(complaint_id: str) -> str:
    """Deterministic split from a stable hash of the id."""
    digest = hashlib.sha256(complaint_id.encode()).hexdigest()
    position = int(digest[:8], 16) / 0xFFFFFFFF
    cumulative = 0.0
    for name, fraction in SPLITS:
        cumulative += fraction
        if position < cumulative:
            return name
    return SPLITS[-1][0]


def fetch_product(product: str, size: int, date_from: str) -> list[dict]:
    query = urllib.parse.urlencode(
        {
            "product": product,
            "has_narrative": "true",
            "size": str(size),
            "no_aggs": "true",
            "date_received_min": date_from,
            "field": "all",
            # No "format" parameter: the API routes format=json to an export
            # endpoint that 404s. The default response is already JSON.
        }
    )
    request = urllib.request.Request(
        f"{API}?{query}", headers={"Accept": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            payload = json.load(response)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        print(f"  {product[:52]:<54} FAILED  {error}")
        return []

    hits = payload.get("hits", {}).get("hits", [])
    rows = []
    for hit in hits:
        source = hit.get("_source", {})
        narrative = (source.get("complaint_what_happened") or "").strip()
        if len(narrative) < 120:
            # Too short to be a meaningful retrieval query.
            continue
        complaint_id = str(source.get("complaint_id") or hit.get("_id"))
        rows.append(
            {
                "complaint_id": complaint_id,
                "date_received": source.get("date_received"),
                "product": source.get("product"),
                "sub_product": source.get("sub_product"),
                "issue": source.get("issue"),
                "sub_issue": source.get("sub_issue"),
                "company": source.get("company"),
                "state": source.get("state"),
                "narrative": narrative,
                "company_response": source.get("company_response"),
                "timely": source.get("timely"),
                "split": assign_split(complaint_id),
            }
        )

    total = payload.get("hits", {}).get("total", {}).get("value", 0)
    print(f"  {product[:52]:<54} {len(rows):>5} kept   (pool {total:,})")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-product", type=int, default=300)
    parser.add_argument("--date-from", default="2023-01-01")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / "data" / "complaints.jsonl"
    )
    args = parser.parse_args()

    print(f"\n  CFPB complaint sample — {args.per_product}/product since {args.date_from}\n")
    rows: list[dict] = []
    for product in PRODUCTS:
        rows.extend(fetch_product(product, args.per_product, args.date_from))
        time.sleep(0.4)

    # The taxonomy was renamed mid-2023; the two credit-reporting labels are the
    # same product and would otherwise be double-counted.
    seen: set[str] = set()
    unique = []
    for row in rows:
        if row["complaint_id"] not in seen:
            seen.add(row["complaint_id"])
            unique.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for row in unique:
            handle.write(json.dumps(row) + "\n")

    counts: dict[str, int] = {}
    for row in unique:
        counts[row["split"]] = counts.get(row["split"], 0) + 1

    print(f"\n  {len(unique):,} complaints  ", end="")
    print("  ".join(f"{name} {counts.get(name, 0):,}" for name, _ in SPLITS))
    print(f"  wrote {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
