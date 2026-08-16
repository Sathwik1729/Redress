"""Load the parsed regulation corpus into memory.

At ~11 K nodes the whole index fits comfortably in RAM, so Phase 3 runs against
numpy arrays rather than Postgres. The interfaces below mirror what pgvector and
tsvector will do later -- same inputs, same ranked output -- so swapping the
backing store does not change the retrievers or the evaluation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

INGEST_OUT = Path(__file__).parent.parent / "ingest" / "out"


@dataclass
class Doc:
    node_id: str
    part: str
    section: str
    citation: str
    heading: str
    body: str
    node_type: str
    text: str          # embed_text: ancestry-prefixed, this is what gets indexed
    interprets: str | None


class Corpus:
    def __init__(self, docs: list[Doc]) -> None:
        self.docs = docs
        self.by_id = {doc.node_id: doc for doc in docs}
        self.index_of = {doc.node_id: i for i, doc in enumerate(docs)}

    def __len__(self) -> int:
        return len(self.docs)

    @property
    def parts(self) -> set[str]:
        return {doc.part for doc in self.docs}

    def part_of(self, node_id: str) -> str | None:
        doc = self.by_id.get(node_id)
        return doc.part if doc else None


def load(out_dir: Path = INGEST_OUT, *, drop_empty: bool = True) -> Corpus:
    docs: list[Doc] = []
    for path in sorted(out_dir.glob("*-nodes.jsonl")):
        for line in path.open():
            row = json.loads(line)
            text = (row.get("embed_text") or "").strip()
            # Section stubs carry a heading but no body. They are legitimate
            # citation targets yet make poor retrieval units, so they are held
            # out of the index by default.
            if drop_empty and not row.get("body"):
                continue
            docs.append(
                Doc(
                    node_id=row["node_id"],
                    part=row["part"],
                    section=row["section"],
                    citation=row["citation"],
                    heading=row.get("heading", ""),
                    body=row.get("body", ""),
                    node_type=row["node_type"],
                    text=text,
                    interprets=row.get("interprets"),
                )
            )
    if not docs:
        raise SystemExit(f"no nodes found in {out_dir}; run ingest/build.py first")
    return Corpus(docs)
