#!/usr/bin/env python3
"""Run the council over complaints and print briefs.

    python run_council.py --limit 1                 # one brief, full text
    python run_council.py --limit 10 --quiet        # batch, metrics only
    python run_council.py --complaint 12345678
    python run_council.py --limit 5 --break-agent harm    # degradation check

Writes a JSON report per batch alongside the ablation reports.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from council import brief as brief_mod  # noqa: E402
from council.orchestrate import run_council  # noqa: E402
from council.pattern import PatternAnalyst  # noqa: E402
from retrieval import corpus as corpus_mod  # noqa: E402
from retrieval.bm25 import BM25  # noqa: E402
from retrieval.classify import PartClassifier  # noqa: E402
from retrieval.embed import Embedder  # noqa: E402
from retrieval.llm import LLM  # noqa: E402
from retrieval.pipeline import Retriever  # noqa: E402
from retrieval.vector import VectorIndex  # noqa: E402

COMPLAINTS = Path(__file__).parent / "ingest" / "data" / "complaints.jsonl"
REPORTS = Path(__file__).parent / "reports"


class BrokenLLM:
    """Wraps an LLM and makes named agents fail, to exercise degradation."""

    def __init__(self, inner, broken: set[str]) -> None:
        self.inner = inner
        self.broken = broken
        self.model = f"{inner.model} (broken: {','.join(sorted(broken))})"
        self.cache = inner.cache
        self.calls = 0

    def generate(self, prompt: str, max_tokens: int = 220) -> str:
        for name, marker in (
            ("extractor", "You extract facts"),
            ("mapper", "You map a consumer complaint"),
            ("harm", "You assess the harm"),
            ("dissent", "You are the dissenting member"),
            ("synthesis", "You are the chair"),
        ):
            if name in self.broken and marker in prompt:
                raise RuntimeError(f"simulated failure in {name}")
        return self.inner.generate(prompt, max_tokens=max_tokens)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--complaint", default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--quiet", action="store_true", help="metrics only")
    parser.add_argument("--break-agent", default="", help="comma-separated agents to fail")
    args = parser.parse_args()

    rows = [json.loads(line) for line in COMPLAINTS.open()]
    if args.complaint:
        queries = [r for r in rows if r["complaint_id"] == args.complaint]
    else:
        queries = [r for r in rows if r.get("split") == args.split]
        queries.sort(key=lambda r: r["complaint_id"])
        random.Random(args.seed).shuffle(queries)
        queries = queries[: args.limit]
    if not queries:
        raise SystemExit("no matching complaints")

    print(f"\n  Council — {len(queries)} complaint(s)\n  {'─' * 68}")
    corpus = corpus_mod.load()
    embedder = Embedder()
    retriever = Retriever(
        corpus,
        bm25=BM25(corpus),
        vectors=VectorIndex(corpus, embedder),
        classifier=PartClassifier(embedder),
    )
    analyst = PatternAnalyst(embedder)
    llm = LLM()
    if args.break_agent:
        llm = BrokenLLM(llm, {a.strip() for a in args.break_agent.split(",") if a.strip()})
    print(f"  corpus {len(corpus):,} nodes | model {llm.model}\n")

    records, started = [], time.time()
    for index, row in enumerate(queries, start=1):
        began = time.time()
        run = run_council(
            complaint_id=row["complaint_id"],
            narrative=row["narrative"],
            company=row.get("company"),
            llm=llm,
            corpus=corpus,
            retriever=retriever,
            pattern_analyst=analyst,
        )
        elapsed = time.time() - began
        ledger = run.ledger

        if not args.quiet:
            print(brief_mod.render(run))
        else:
            disposition = run.synthesis.get("disposition", "—")
            print(f"  [{index:>3}/{len(queries)}] {row['complaint_id']:<10}"
                  f" {elapsed:>5.0f}s  {disposition:<26}"
                  f" cites {ledger.accepted_citations}✓/{ledger.rejected_citations}✗"
                  f"  degraded={len(run.unavailable)}")

        records.append({
            "complaint_id": row["complaint_id"],
            "product": row.get("product"),
            "company": row.get("company"),
            "disposition": run.synthesis.get("disposition"),
            "confidence": run.synthesis.get("confidence"),
            "claims": [
                {"claim": c["claim"], "node_id": c["node_id"], "citation": c["citation"]}
                for c in run.claims
            ],
            "objections": run.objections,
            "unavailable": run.unavailable,
            "seconds": round(elapsed, 1),
            "ledger": ledger.summary(),
        })

    # ---- batch metrics -----------------------------------------------------
    accepted = sum(r["ledger"]["citations_accepted"] for r in records)
    rejected = sum(r["ledger"]["citations_rejected"] for r in records)
    with_dissent = sum(1 for r in records if r["objections"])
    degraded = sum(1 for r in records if r["unavailable"])
    resolvable = all(
        claim["node_id"] in corpus.by_id for r in records for claim in r["claims"]
    )

    print(f"\n  {'─' * 68}")
    print(f"  complaints            {len(records)}")
    print(f"  wall clock            {time.time() - started:.0f}s"
          f"   ({(time.time() - started) / len(records):.0f}s per case)")
    print(f"  citations accepted    {accepted}")
    print(f"  citations rejected    {rejected}   by the resolution gate")
    print(f"  citation existence    {'100%' if resolvable else 'FAILED'}"
          f"   every rendered citation resolves to a corpus row")
    print(f"  runs with dissent     {with_dissent}/{len(records)}")
    print(f"  degraded runs         {degraded}/{len(records)}")
    dispositions: dict[str, int] = {}
    for record in records:
        dispositions[record["disposition"] or "—"] = (
            dispositions.get(record["disposition"] or "—", 0) + 1
        )
    print("  dispositions:")
    for name, count in sorted(dispositions.items(), key=lambda kv: -kv[1]):
        print(f"    {count:>3}  {name}")

    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = REPORTS / f"council-{args.split}-{stamp}.json"
    path.write_text(json.dumps({
        "generated_at": stamp,
        "model": llm.model,
        "broken_agents": args.break_agent or None,
        "citation_existence_ok": resolvable,
        "records": records,
    }, indent=2))
    print(f"\n  wrote {path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
