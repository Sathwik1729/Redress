"""Pattern analysis over the historical complaint corpus.

Deliberately not an LLM agent. Every number here is computed from the 3,402
sampled CFPB complaints, so "this institution has 41 similar complaints and
answers 12% of them late" is a fact about the data rather than something a
language model recalled. The design doc's Pattern Analyst is specified this way
for exactly that reason, and it makes the stage free.

Only the train split is searched. Letting a test-split complaint find itself
among its own neighbours would be leakage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from retrieval.embed import Embedder, normalise

COMPLAINTS = Path(__file__).parent.parent / "ingest" / "data" / "complaints.jsonl"


@dataclass
class PatternResult:
    similar_count: int
    neighbours: list[dict]
    company_total: int
    company_untimely: int
    untimely_rate: str
    sector_untimely_rate: str
    top_issues: list[tuple[str, int]]
    relief_rate: str


class PatternAnalyst:
    def __init__(self, embedder: Embedder, *, split: str = "train",
                 source: Path = COMPLAINTS) -> None:
        rows = [json.loads(line) for line in source.open()]
        self.rows = [r for r in rows if r.get("split") == split]
        if not self.rows:
            raise SystemExit(f"no {split}-split complaints in {source}")
        self.embedder = embedder
        self.matrix = normalise(
            self.embedder.embed([r["narrative"] for r in self.rows])
        )
        untimely = sum(1 for r in self.rows if r.get("timely") == "No")
        self._sector_rate = untimely / len(self.rows)

    def analyse(self, narrative: str, company: str | None, *, k: int = 8) -> PatternResult:
        vector = normalise(self.embedder.embed([narrative]))[0]
        scores = self.matrix @ vector
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]

        neighbours = [
            {
                "complaint_id": self.rows[i]["complaint_id"],
                "similarity": round(float(scores[i]), 3),
                "product": self.rows[i]["product"],
                "issue": self.rows[i]["issue"],
                "company": self.rows[i]["company"],
                "company_response": self.rows[i].get("company_response"),
            }
            for i in top
        ]

        same_company = [
            r for r in self.rows
            if company and r.get("company") and r["company"].lower() == company.lower()
        ]
        untimely = sum(1 for r in same_company if r.get("timely") == "No")

        issues: dict[str, int] = {}
        for row in same_company:
            issues[row["issue"]] = issues.get(row["issue"], 0) + 1

        # Relief rate among the nearest prior complaints: a data-grounded prior
        # for the forecast, rather than something the model has to guess.
        relieved = sum(
            1 for n in neighbours
            if n["company_response"] and "relief" in n["company_response"].lower()
        )
        return PatternResult(
            relief_rate=f"{relieved / len(neighbours):.0%}" if neighbours else "n/a",
            similar_count=len(neighbours),
            neighbours=neighbours,
            company_total=len(same_company),
            company_untimely=untimely,
            untimely_rate=(
                f"{untimely / len(same_company):.0%}" if same_company else "n/a"
            ),
            sector_untimely_rate=f"{self._sector_rate:.0%}",
            top_issues=sorted(issues.items(), key=lambda kv: -kv[1])[:3],
        )
