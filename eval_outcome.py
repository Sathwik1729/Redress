#!/usr/bin/env python3
"""Score the council's forecast against what the institution actually did.

    python eval_outcome.py                      # baselines on the full test split
    python eval_outcome.py --council 40         # + the council on a subset

Target is CFPB's own `company_response`, collapsed to relief vs explanation.
Base rate is ~21% relief, so accuracy is reported but macro-F1 and relief recall
are the numbers that mean anything: a predictor that never says "relief" scores
79% accuracy and is useless.

The council is far too slow to run over 485 queries, so when --council is given
every baseline is re-scored on exactly the same subset. Comparing a subset model
against full-split baselines would be meaningless.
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

from council import outcome as outcome_mod  # noqa: E402
from council.orchestrate import run_council  # noqa: E402
from council.pattern import PatternAnalyst  # noqa: E402
from retrieval import corpus as corpus_mod  # noqa: E402
from retrieval.bm25 import BM25  # noqa: E402
from retrieval.classify import PartClassifier  # noqa: E402
from retrieval.embed import Embedder  # noqa: E402
from retrieval.llm import LLM  # noqa: E402
from retrieval.pipeline import Retriever  # noqa: E402
from retrieval.vector import VectorIndex  # noqa: E402

REPORTS = Path(__file__).parent / "reports"


def header(title: str, n: int) -> None:
    print(f"\n  {title} — n={n}")
    print(f"  {'─' * 74}")
    print(f"  {'predictor':<24} {'acc':>7} {'macroF1':>8} {'relief P':>9}"
          f" {'relief R':>9} {'relief F1':>10} {'#relief':>8}")
    print(f"  {'─' * 74}")


def show(s: outcome_mod.Scores) -> None:
    print(f"  {s.name:<24} {s.accuracy:>6.1%} {s.macro_f1:>8.3f}"
          f" {s.relief_precision:>9.3f} {s.relief_recall:>9.3f}"
          f" {s.relief_f1:>10.3f} {s.predicted_relief:>8}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--council", type=int, default=0,
                        help="run the council over N test complaints")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    train = outcome_mod.load("train")
    dev = outcome_mod.load("dev")
    test = outcome_mod.load("test")
    base_rate = sum(r["outcome"] == outcome_mod.RELIEF for r in test) / len(test)

    print(f"\n  Outcome forecast — CFPB company_response, collapsed to relief"
          f" vs explanation")
    print(f"  {'─' * 74}")
    print(f"  train {len(train):,}   dev {len(dev):,}   test {len(test):,}")
    print(f"  test base rate: {base_rate:.1%} relief")

    embedder = Embedder()
    majority = outcome_mod.MajorityBaseline(train)
    product = outcome_mod.ProductPriorBaseline(train)
    neighbours = outcome_mod.NeighbourBaseline(train, embedder)

    threshold, dev_macro = outcome_mod.tune_threshold(neighbours, dev)
    neighbours.threshold = threshold
    print(f"  kNN relief threshold tuned on dev: {threshold} (dev macro-F1 {dev_macro:.3f})")

    predictors = [majority, product, neighbours]

    header("Baselines, full test split", len(test))
    truth = [r["outcome"] for r in test]
    results = {}
    for predictor in predictors:
        s = outcome_mod.score(predictor.name, truth, predictor.predict(test))
        results[predictor.name] = s.__dict__
        show(s)

    council_records = []
    if args.council:
        subset = list(test)
        random.Random(args.seed).shuffle(subset)
        subset = subset[: args.council]

        corpus = corpus_mod.load()
        retriever = Retriever(
            corpus, bm25=BM25(corpus),
            vectors=VectorIndex(corpus, embedder),
            classifier=PartClassifier(embedder),
        )
        analyst = PatternAnalyst(embedder)
        llm = LLM()

        print(f"\n  running the council over {len(subset)} complaints"
              f" (~80s each, this takes a while)")
        started = time.time()
        predicted = []
        for index, row in enumerate(subset, start=1):
            run = run_council(
                complaint_id=row["complaint_id"], narrative=row["narrative"],
                company=row.get("company"), llm=llm, corpus=corpus,
                retriever=retriever, pattern_analyst=analyst,
            )
            guess = run.synthesis.get("predicted_outcome") or outcome_mod.EXPLANATION
            predicted.append(guess)
            council_records.append({
                "complaint_id": row["complaint_id"],
                "product": row["product"],
                "truth": row["outcome"],
                "predicted": guess,
                "relief_likelihood": run.synthesis.get("relief_likelihood"),
                "disposition": run.synthesis.get("disposition"),
                "unavailable": run.unavailable,
            })
            mark = "✓" if guess == row["outcome"] else "✗"
            print(f"    [{index:>3}/{len(subset)}] {mark} truth={row['outcome']:<12}"
                  f" pred={guess:<12} {(time.time() - started) / index:>5.0f}s/case")

        subset_truth = [r["outcome"] for r in subset]
        header("Same subset — every predictor, comparable", len(subset))
        for predictor in predictors:
            show(outcome_mod.score(predictor.name, subset_truth, predictor.predict(subset)))
        council_scores = outcome_mod.score("council (LLM)", subset_truth, predicted)
        show(council_scores)
        results["council"] = council_scores.__dict__
        results["council_n"] = len(subset)

    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = REPORTS / f"outcome-{stamp}.json"
    path.write_text(json.dumps({
        "generated_at": stamp,
        "target": "company_response -> relief | explanation",
        "test_base_rate_relief": base_rate,
        "knn_threshold": threshold,
        "results": results,
        "council_records": council_records,
    }, indent=2, default=str))
    print(f"\n  wrote {path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
