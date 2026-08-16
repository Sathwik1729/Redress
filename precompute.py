#!/usr/bin/env python3
"""Warm the embedding cache for the corpus and the evaluation queries.

Split out from the evaluation so a slow one-time cost is not paid inside a
timing loop, and so the ablation can be re-run instantly while tuning.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from retrieval import corpus as corpus_mod  # noqa: E402
from retrieval.embed import Embedder  # noqa: E402

COMPLAINTS = Path(__file__).parent / "ingest" / "data" / "complaints.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--skip-queries", action="store_true")
    args = parser.parse_args()

    embedder = Embedder()
    print(f"\n  model {embedder.model}   cache holds {len(embedder):,} vectors\n")

    corpus = corpus_mod.load()
    print(f"  corpus: {len(corpus):,} nodes")
    started = time.time()
    embedder.embed([doc.text for doc in corpus.docs],
                   batch_size=args.batch_size, progress=True)
    print(f"  corpus embedded in {time.time() - started:.0f}s")

    if not args.skip_queries and COMPLAINTS.exists():
        rows = [json.loads(line) for line in COMPLAINTS.open()]
        print(f"\n  queries: {len(rows):,} complaint narratives")
        started = time.time()
        embedder.embed([r["narrative"] for r in rows],
                       batch_size=args.batch_size, progress=True)
        print(f"  queries embedded in {time.time() - started:.0f}s")

    embedder.flush()
    print(f"\n  cache now holds {len(embedder):,} vectors at {embedder.store}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
