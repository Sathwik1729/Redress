#!/usr/bin/env python3
"""Retrieval ablation against CFPB-derived ground truth.

    python eval.py --split test
    python eval.py --split test --limit 120        # includes the LLM stages
    python eval.py --split dev --configs bm25,vector,rrf

Prints the ablation table and writes a dated JSON report. The LLM stages are
far slower than the lexical ones, so --limit runs every configuration over the
same query subset; mixing sample sizes across rows would make the deltas
meaningless, and the table always states which n it used.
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

from retrieval import corpus as corpus_mod  # noqa: E402
from retrieval import goldset  # noqa: E402
from retrieval.bm25 import BM25  # noqa: E402
from retrieval.classify import PartClassifier  # noqa: E402
from retrieval.embed import Embedder  # noqa: E402
from retrieval.llm import LLM  # noqa: E402
from retrieval.metrics import Accumulator  # noqa: E402
from retrieval.pipeline import ABLATION, Retriever  # noqa: E402
from retrieval.vector import VectorIndex  # noqa: E402

COMPLAINTS = Path(__file__).parent / "ingest" / "data" / "complaints.jsonl"
REPORTS = Path(__file__).parent / "reports"


def load_queries(split: str, limit: int | None, seed: int) -> tuple[list[dict], dict[str, int]]:
    rows = [json.loads(line) for line in COMPLAINTS.open()]
    rows = [r for r in rows if r.get("split") == split]
    usable, dropped = goldset.usable(rows)
    usable.sort(key=lambda r: r["complaint_id"])
    if limit and limit < len(usable):
        random.Random(seed).shuffle(usable)
        usable = usable[:limit]
        usable.sort(key=lambda r: r["complaint_id"])
    return usable, dropped


def run_config(retriever, corpus, config, queries) -> tuple[dict, dict[str, dict]]:
    """Returns (overall summary, per-product summaries).

    The aggregate hides a lot. A configuration can gain two points overall while
    collapsing on one product, and with six parts of wildly different size that
    is a real risk worth seeing.
    """
    accumulator = Accumulator(k=config.top_k)
    by_product: dict[str, Accumulator] = {}

    for row in queries:
        results, latency = retriever.retrieve(row["narrative"], config)
        relevance = [
            goldset.is_relevant(row["product"], corpus.part_of(node_id))
            for node_id in results
        ]
        accumulator.add(relevance, latency)
        product = row["product"]
        by_product.setdefault(product, Accumulator(k=config.top_k)).add(relevance, latency)

    return accumulator.summary(), {p: a.summary() for p, a in by_product.items()}


def _delta(current: float, previous: float | None) -> str:
    if previous is None:
        return "     —"
    diff = (current - previous) * 100
    if abs(diff) < 0.05:
        return "   ±0.0"
    return f"  {diff:+5.1f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=("train", "dev", "test"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--configs", default="")
    parser.add_argument("--no-llm", action="store_true",
                        help="skip configurations needing the local LLM")
    args = parser.parse_args()

    selected = ABLATION
    if args.configs:
        wanted = {name.strip() for name in args.configs.split(",")}
        selected = [c for c in ABLATION if c.name in wanted]
    if args.no_llm:
        selected = [c for c in selected if not c.needs_llm]
    if not selected:
        raise SystemExit("no configurations selected")

    queries, dropped = load_queries(args.split, args.limit, args.seed)
    if not queries:
        raise SystemExit(f"no usable queries in split '{args.split}'")

    print(f"\n  Retrieval ablation — split '{args.split}', {len(queries)} queries")
    print(f"  {'─' * 76}")

    corpus = corpus_mod.load()
    print(f"  corpus            {len(corpus):,} nodes across {len(corpus.parts)} CFR parts")

    # Built only when a selected configuration needs them: the vector index has
    # to embed the whole corpus on a cold cache, which is minutes of work that a
    # BM25-only run should not pay for.
    bm25 = None
    if any(c.use_bm25 for c in selected):
        started = time.time()
        bm25 = BM25(corpus)
        print(f"  bm25 index        {len(bm25.postings):,} terms"
              f"   ({time.time() - started:.1f}s)")

    embedder = Embedder()
    vectors = None
    if any(c.use_vector for c in selected):
        vectors = VectorIndex(corpus, embedder)
        print(f"  vector index      {vectors.matrix.shape[0]:,} x {vectors.matrix.shape[1]}"
              f"   ({embedder.model})")

    llm = None
    if any(c.needs_llm for c in selected):
        llm = LLM()
        print(f"  llm               {llm.model}   ({len(llm.cache):,} cached responses)")

    classifier = None
    if any(c.use_filter for c in selected):
        classifier = PartClassifier(embedder)
        print(f"  part classifier   kNN k={classifier.k} over"
              f" {classifier.matrix.shape[0]:,} train narratives")

    retriever = Retriever(
        corpus, bm25=bm25, vectors=vectors, llm=llm, classifier=classifier
    )

    if dropped:
        total_dropped = sum(dropped.values())
        print(f"\n  excluded {total_dropped} queries with no confident CFR mapping:")
        for reason, count in sorted(dropped.items(), key=lambda kv: -kv[1]):
            print(f"    {count:>4}  {reason}")

    classifier_stats = None
    if classifier is not None:
        # The filter can never beat its own classifier, so report the ceiling
        # before reporting what retrieval did underneath it.
        coverage = next(c.filter_coverage for c in selected if c.use_filter)
        predictions = classifier.predict_many(
            [row["narrative"] for row in queries], coverage=coverage
        )
        top1 = sum(
            1
            for row, pred in zip(queries, predictions)
            if pred.parts and pred.parts[0] in goldset.parts_for(row["product"])
        )
        contains = sum(
            1
            for row, pred in zip(queries, predictions)
            if set(pred.parts) & goldset.parts_for(row["product"])
        )
        widths = sum(len(p.parts) for p in predictions) / len(predictions)
        classifier_stats = {
            "top1_accuracy": top1 / len(queries),
            "set_accuracy": contains / len(queries),
            "mean_parts_selected": widths,
            "coverage": coverage,
        }
        print(f"\n  part classifier (coverage={coverage:.2f})")
        print(f"    top-1 correct              {top1}/{len(queries)}"
              f"   {top1 / len(queries):6.1%}")
        print(f"    gold part in selected set  {contains}/{len(queries)}"
              f"   {contains / len(queries):6.1%}   <- ceiling for a hard filter")
        print(f"    mean parts selected        {widths:.2f}")

    print(f"\n  {'configuration':<26} {'R@1':>7} {'Δ':>7} {'R@3':>7} {'R@10':>7}"
          f" {'nDCG@10':>8} {'MRR':>7} {'P@10':>7} {'p50 ms':>9}")
    print(f"  {'─' * 76}")

    results = {}
    per_product = {}
    previous = None
    for config in selected:
        began = time.time()
        summary, breakdown = run_config(retriever, corpus, config, queries)
        summary["wall_s"] = round(time.time() - began, 1)
        results[config.name] = {"label": config.label, **summary}
        per_product[config.name] = breakdown
        headline = summary["recall@1"]
        print(
            f"  {config.label:<26} {headline:>6.1%} {_delta(headline, previous):>7}"
            f" {summary['recall@3']:>6.1%} {summary['recall@10']:>6.1%}"
            f" {summary['ndcg@10']:>8.3f} {summary['mrr']:>7.3f}"
            f" {summary['precision@10']:>7.3f} {summary['p50_ms']:>9.1f}"
        )
        previous = headline

    if len(selected) > 1:
        first = results[selected[0].name]
        last = results[selected[-1].name]
        print(f"  {'─' * 76}")
        print(f"  end to end vs {selected[0].label}:"
              f"  R@1 {first['recall@1']:.1%} → {last['recall@1']:.1%}"
              f" ({(last['recall@1'] - first['recall@1']) * 100:+.1f})"
              f"   nDCG {first['ndcg@10']:.3f} → {last['ndcg@10']:.3f}"
              f" ({last['ndcg@10'] - first['ndcg@10']:+.3f})")
    print("\n  R@1 is the headline: part-level ground truth makes R@10 saturate.")

    best = selected[-1].name
    breakdown = per_product[best]
    print(f"\n  R@1 by product — {results[best]['label']}")
    print(f"  {'─' * 76}")
    for product, summary in sorted(breakdown.items(), key=lambda kv: kv[1]["recall@1"]):
        parts = ",".join(sorted(goldset.parts_for(product) or []))
        count = int(summary["queries"])
        print(f"    {summary['recall@1']:>6.1%}  n={count:<4} [{parts:<10}] {product[:44]}")

    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "generated_at": stamp,
        "split": args.split,
        "queries": len(queries),
        "excluded": dropped,
        "corpus_nodes": len(corpus),
        "embedding_model": embedder.model,
        "llm_model": llm.model if llm else None,
        "gold_set": "part-level relevance derived from CFPB product labels",
        "results": results,
        "by_product": per_product,
        "classifier": classifier_stats,
    }
    path = REPORTS / f"ablation-{args.split}-{stamp}.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\n  wrote {path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
