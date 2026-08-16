#!/usr/bin/env python3
"""Download CFR parts from the eCFR versioner API.

    python fetch.py                 # all six parts Redress indexes
    python fetch.py 1006 1026       # just these
    python fetch.py --date 2026-08-01

The date is pinned rather than defaulted to "today" so a corpus build is
reproducible: two people running this a month apart should get identical input,
and a citation in a stored brief should still mean what it meant when written.
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://www.ecfr.gov/api/versioner/v1/full"
TITLE = 12
DEFAULT_DATE = "2026-08-01"

# The CFPB-administered parts covering the bulk of complaint volume.
PARTS = {
    "1002": "Reg B — Equal Credit Opportunity",
    "1005": "Reg E — Electronic Fund Transfers",
    "1006": "Reg F — Debt Collection Practices",
    "1022": "Reg V — Fair Credit Reporting",
    "1024": "Reg X — RESPA / Mortgage Servicing",
    "1026": "Reg Z — Truth in Lending",
}


def fetch(part: str, date: str, out_dir: Path) -> Path | None:
    url = f"{BASE}/{date}/title-{TITLE}.xml?part={part}"
    destination = out_dir / f"title-{TITLE}-part-{part}.xml"

    if destination.exists():
        print(f"  {part}  {PARTS.get(part, ''):<38} cached  {destination.stat().st_size:>9,} B")
        return destination

    try:
        with urllib.request.urlopen(url, timeout=180) as response:
            payload = response.read()
    except (urllib.error.URLError, TimeoutError) as error:
        print(f"  {part}  {PARTS.get(part, ''):<38} FAILED  {error}")
        return None

    destination.write_bytes(payload)
    print(f"  {part}  {PARTS.get(part, ''):<38} ok      {len(payload):>9,} B")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="*", default=[], help="part numbers; default all six")
    parser.add_argument("--date", default=DEFAULT_DATE, help="version date to pin")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    parts = args.parts or list(PARTS)

    print(f"\n  eCFR title {TITLE}, version {args.date}\n")
    results = [fetch(part, args.date, args.out) for part in parts]
    failed = sum(1 for r in results if r is None)
    print(f"\n  {len(results) - failed}/{len(results)} parts available in {args.out}\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
