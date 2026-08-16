"""Per-agent accounting: tokens, latency, cost, and failures.

Recorded per run so an old brief stays explainable after a model swap, and so
"what does a case cost" has an answer that is measured rather than estimated.

Failures are first-class rows. An agent that dies leaves a record saying so,
which is what lets the synthesiser lower its confidence and the renderer print a
missing-section marker instead of silence.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

# Local inference has no per-token price. The rates below are placeholders that
# make the ledger's arithmetic exercisable and get replaced with real numbers on
# the day this moves to a hosted model.
USD_PER_1K_IN = 0.0
USD_PER_1K_OUT = 0.0


@dataclass
class Entry:
    agent: str
    status: str                 # ok | failed | skipped
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    attempts: int = 1
    error: str | None = None
    note: str | None = None

    @property
    def cost_usd(self) -> float:
        return (
            self.tokens_in / 1000 * USD_PER_1K_IN
            + self.tokens_out / 1000 * USD_PER_1K_OUT
        )


@dataclass
class Ledger:
    model: str = ""
    entries: list[Entry] = field(default_factory=list)
    rejected_citations: int = 0
    accepted_citations: int = 0

    def record(self, entry: Entry) -> Entry:
        self.entries.append(entry)
        return entry

    def timer(self) -> "Timer":
        return Timer()

    @property
    def failed(self) -> list[str]:
        return [e.agent for e in self.entries if e.status == "failed"]

    @property
    def tokens_in(self) -> int:
        return sum(e.tokens_in for e in self.entries)

    @property
    def tokens_out(self) -> int:
        return sum(e.tokens_out for e in self.entries)

    @property
    def latency_ms(self) -> float:
        return sum(e.latency_ms for e in self.entries)

    @property
    def cost_usd(self) -> float:
        return sum(e.cost_usd for e in self.entries)

    @property
    def citation_acceptance(self) -> float:
        total = self.accepted_citations + self.rejected_citations
        return self.accepted_citations / total if total else 1.0

    def summary(self) -> dict:
        return {
            "model": self.model,
            "agents": [asdict(e) | {"cost_usd": e.cost_usd} for e in self.entries],
            "failed": self.failed,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "latency_ms": round(self.latency_ms, 1),
            "cost_usd": round(self.cost_usd, 6),
            "citations_accepted": self.accepted_citations,
            "citations_rejected": self.rejected_citations,
            "citation_acceptance": round(self.citation_acceptance, 4),
        }


class Timer:
    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.ms = (time.perf_counter() - self._start) * 1000

    @property
    def elapsed_ms(self) -> float:
        return getattr(self, "ms", (time.perf_counter() - self._start) * 1000)
