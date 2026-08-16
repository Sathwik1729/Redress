"""Retarget the council's judgement onto a label that exists.

Phase 4 shipped an invented disposition taxonomy and it collapsed: all eight
runs returned "refer to regulator", because every complaint in this corpus had
already been filed with the regulator. The taxonomy described an intake queue;
the data is a regulator's post-intake queue. The brief's scaffolding was
measured -- citations, degradation, dissent yield -- while its central judgement
was not measured at all.

CFPB records what the institution actually did. That is a real outcome on every
row, so the council's judgement becomes checkable:

    Closed with explanation          78.6%
    Closed with non-monetary relief  14.3%
    Closed with monetary relief       6.5%
    Untimely response                 0.6%

Collapsed to a binary. RELIEF (monetary or non-monetary) against EXPLANATION is
the operationally useful question -- which complaints warrant remediation -- and
it avoids a four-class problem where two classes are too rare to learn. Base
rate is 20.8% relief, so accuracy is a trap: always predicting the majority
scores 79% while finding nothing. Macro-F1 and relief recall are the metrics
that mean anything here.

This is forecasting institutional behaviour, not a normative recommendation.
Both are useful and they are not the same thing, so the synthesiser now emits
each separately and only the forecast is scored.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from retrieval.embed import Embedder, normalise

COMPLAINTS = Path(__file__).parent.parent / "ingest" / "data" / "complaints.jsonl"

RELIEF = "relief"
EXPLANATION = "explanation"


def to_binary(company_response: str | None) -> str | None:
    """Map a CFPB response to the two-class target, or None if unusable."""
    if not company_response:
        return None
    lowered = company_response.lower()
    if "relief" in lowered:
        return RELIEF
    if "explanation" in lowered:
        return EXPLANATION
    # "Untimely response" says the company missed the clock, not what it did.
    return None


def load(split: str, source: Path = COMPLAINTS) -> list[dict]:
    rows = [json.loads(line) for line in source.open()]
    out = []
    for row in rows:
        if row.get("split") != split:
            continue
        label = to_binary(row.get("company_response"))
        if label is None:
            continue
        out.append(row | {"outcome": label})
    return out


# --------------------------------------------------------------------- scoring


@dataclass
class Scores:
    name: str
    n: int
    accuracy: float
    macro_f1: float
    relief_precision: float
    relief_recall: float
    relief_f1: float
    predicted_relief: int


def score(name: str, truth: list[str], predicted: list[str]) -> Scores:
    assert len(truth) == len(predicted)
    n = len(truth)

    def f1_for(label: str) -> tuple[float, float, float]:
        tp = sum(1 for t, p in zip(truth, predicted) if t == label and p == label)
        fp = sum(1 for t, p in zip(truth, predicted) if t != label and p == label)
        fn = sum(1 for t, p in zip(truth, predicted) if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return precision, recall, f1

    relief_p, relief_r, relief_f1 = f1_for(RELIEF)
    _, _, explanation_f1 = f1_for(EXPLANATION)

    return Scores(
        name=name,
        n=n,
        accuracy=sum(1 for t, p in zip(truth, predicted) if t == p) / n if n else 0.0,
        macro_f1=(relief_f1 + explanation_f1) / 2,
        relief_precision=relief_p,
        relief_recall=relief_r,
        relief_f1=relief_f1,
        predicted_relief=sum(1 for p in predicted if p == RELIEF),
    )


# ------------------------------------------------------------------- baselines


class MajorityBaseline:
    """Always predict the training majority. The number any model must beat."""

    name = "majority class"

    def __init__(self, train: list[dict]) -> None:
        self.label = Counter(r["outcome"] for r in train).most_common(1)[0][0]

    def predict(self, rows: list[dict]) -> list[str]:
        return [self.label] * len(rows)


class ProductPriorBaseline:
    """Predict relief when the complaint's product exceeds a relief rate.

    Deliberately crude, and informative precisely because it is: the relief rate
    ranges from 2.8% for student loans to 50.9% for credit reporting, so a model
    that cannot beat a single lookup on the product label is adding nothing.
    """

    name = "product prior"

    def __init__(self, train: list[dict], threshold: float = 0.30) -> None:
        counts: dict[str, list[int]] = {}
        for row in train:
            counts.setdefault(row["product"], []).append(row["outcome"] == RELIEF)
        self.rates = {p: sum(v) / len(v) for p, v in counts.items()}
        self.threshold = threshold
        self.fallback = sum(r["outcome"] == RELIEF for r in train) / len(train)

    def predict(self, rows: list[dict]) -> list[str]:
        return [
            RELIEF
            if self.rates.get(r["product"], self.fallback) >= self.threshold
            else EXPLANATION
            for r in rows
        ]


class NeighbourBaseline:
    """kNN over train-split narrative embeddings.

    Free -- the narratives are already embedded for retrieval -- and the honest
    bar for the council. Phase 3 found the LLM stages underperformed cheap
    lexical retrieval, so whether a 79-second council beats a matrix multiply is
    a genuinely open question rather than a rhetorical one.
    """

    name = "kNN over narratives"

    def __init__(self, train: list[dict], embedder: Embedder, k: int = 25,
                 threshold: float = 0.5) -> None:
        self.train = train
        self.k = k
        self.threshold = threshold
        self.embedder = embedder
        self.matrix = normalise(embedder.embed([r["narrative"] for r in train]))
        self.labels = np.array([r["outcome"] == RELIEF for r in train], dtype=np.float32)

    def relief_probability(self, rows: list[dict]) -> np.ndarray:
        vectors = normalise(self.embedder.embed([r["narrative"] for r in rows]))
        similarity = vectors @ self.matrix.T
        neighbours = np.argpartition(-similarity, min(self.k, similarity.shape[1] - 1))[
            :, : self.k
        ]
        out = np.zeros(len(rows), dtype=np.float32)
        for i in range(len(rows)):
            picked = neighbours[i]
            weights = np.clip(similarity[i, picked], 0.0, None)
            total = weights.sum()
            out[i] = float(weights @ self.labels[picked] / total) if total else 0.0
        return out

    def predict(self, rows: list[dict]) -> list[str]:
        probability = self.relief_probability(rows)
        return [RELIEF if p >= self.threshold else EXPLANATION for p in probability]


def tune_threshold(
    baseline: NeighbourBaseline, dev: list[dict]
) -> tuple[float, float]:
    """Pick the relief threshold on dev by macro-F1. Never on test."""
    probability = baseline.relief_probability(dev)
    truth = [r["outcome"] for r in dev]
    best = (0.5, -1.0)
    for candidate in np.arange(0.10, 0.71, 0.02):
        predicted = [RELIEF if p >= candidate else EXPLANATION for p in probability]
        macro = score("t", truth, predicted).macro_f1
        if macro > best[1]:
            best = (round(float(candidate), 2), macro)
    return best
