"""Query expansion and listwise reranking via a local LLM.

Both stages address the central retrieval problem in this domain: the register
gap. Consumers write

    "they kept calling me at work after I told them to stop"

and the regulation says

    "communication at the consumer's place of employment"
    "unusual time or place"

Lexical overlap is close to zero and embedding similarity is mediocre, because
the two texts are written by different professions for different readers.

Expansion rewrites the narrative into regulatory register before retrieval.
Reranking is listwise -- one call scoring a whole candidate list -- rather than
a pointwise cross-encoder call per document, because a pointwise pass over 30
candidates per query is 30x the calls for a marginal ordering gain at this
corpus size.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

OLLAMA = "http://localhost:11434/api/generate"
# qwen2.5:3b rather than 7b: the 7b needs 4.3 GiB and cannot be resident
# alongside the embedding model on this machine. The eval report records which
# model produced a given table, because the LLM stages are not comparable
# across model sizes.
MODEL = "qwen2.5:3b"
CACHE_DIR = Path(__file__).parent.parent / "cache"

EXPANSION_PROMPT = """You rewrite consumer finance complaints into the language \
used in federal consumer-protection regulations.

Complaint:
{narrative}

Write 4 short search queries that would find the regulatory provisions this \
complaint implicates. Use regulatory terminology, not the consumer's wording. \
Each query is one line, no numbering, no explanation, no preamble.

Queries:"""

RERANK_PROMPT = """A consumer filed this complaint:

{narrative}

Below are numbered excerpts from federal consumer-protection regulations. \
Choose the {keep} most relevant to this complaint.

{candidates}

Reply with only the numbers of your choices, most relevant first, separated by \
commas. No explanation."""


class LLM:
    """Thin Ollama wrapper with a disk cache keyed by prompt."""

    def __init__(self, model: str = MODEL, cache_dir: Path = CACHE_DIR) -> None:
        self.model = model
        self.cache_path = cache_dir / f"llm_{model.replace(':', '_')}.jsonl"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, str] = {}
        if self.cache_path.exists():
            for line in self.cache_path.open():
                try:
                    row = json.loads(line)
                    self.cache[row["prompt"]] = row["response"]
                except (json.JSONDecodeError, KeyError):
                    continue
        self.calls = 0

    def generate(self, prompt: str, *, max_tokens: int = 220) -> str:
        if prompt in self.cache:
            return self.cache[prompt]

        payload = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            }
        ).encode()
        request = urllib.request.Request(
            OLLAMA, data=payload, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            body = json.load(response)

        text = (body.get("response") or "").strip()
        self.cache[prompt] = text
        self.calls += 1
        with self.cache_path.open("a") as handle:
            handle.write(json.dumps({"prompt": prompt, "response": text}) + "\n")
        return text


def expand(llm: LLM, narrative: str, *, max_queries: int = 4) -> list[str]:
    """Narrative -> regulatory-register queries. Falls back to the raw text."""
    raw = llm.generate(EXPANSION_PROMPT.format(narrative=narrative[:2500]))
    queries = []
    for line in raw.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"')
        if 8 < len(line) < 220 and not line.lower().startswith(("here", "quer", "sure")):
            queries.append(line)
    return queries[:max_queries] or [narrative[:500]]


def rerank(
    llm: LLM,
    narrative: str,
    candidates: list[tuple[str, str]],
    *,
    keep: int = 10,
) -> list[str]:
    """Listwise rerank. `candidates` is [(node_id, snippet)]; returns node_ids.

    Anything the model omits is appended in its original order, so reranking can
    reorder the list but never silently drop candidates -- a model that returns
    garbage degrades to the input ranking rather than to an empty result.
    """
    if len(candidates) <= keep:
        return [node_id for node_id, _ in candidates]

    listing = "\n".join(
        f"{i}. {snippet[:340]}" for i, (_, snippet) in enumerate(candidates, start=1)
    )
    raw = llm.generate(
        RERANK_PROMPT.format(narrative=narrative[:1800], keep=keep, candidates=listing),
        max_tokens=90,
    )

    order: list[str] = []
    seen: set[str] = set()
    for match in re.findall(r"\d+", raw):
        index = int(match) - 1
        if 0 <= index < len(candidates):
            node_id = candidates[index][0]
            if node_id not in seen:
                seen.add(node_id)
                order.append(node_id)

    for node_id, _ in candidates:
        if node_id not in seen:
            order.append(node_id)
            seen.add(node_id)
    return order
