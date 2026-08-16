"""Parse an eCFR part XML document into citable nodes.

One node per leaf paragraph. Each node keeps its own body but is embedded with
its ancestry prefixed, so a fragment like "at any unusual time or place" carries
the context that it sits under § 1006.6(b)(1) on consumer communications.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from .markers import HierarchyStack, format_path
from .segment import segment_paragraph
from .xref import Xref, extract

RULE = "rule"
DEFINITION = "definition"
INTERPRETATION = "interpretation"
APPENDIX = "appendix"


@dataclass
class RegNode:
    node_id: str
    part: str
    section: str
    path: tuple[str, ...]
    citation: str
    heading: str
    body: str
    node_type: str
    depth: int
    subpart: str | None = None
    subpart_heading: str = ""
    section_heading: str = ""
    interprets: str | None = None
    comment_number: str | None = None
    xrefs: list[Xref] = field(default_factory=list)
    embed_text: str = ""

    @property
    def token_estimate(self) -> int:
        return max(1, len(self.embed_text) // 4)


def _text(element: ET.Element) -> str:
    return " ".join("".join(element.itertext()).split())


def _section_number(head: str) -> str:
    """'§ 1006.14 Harassing...' -> '1006.14'"""
    cleaned = head.lstrip("§ ").strip()
    return cleaned.split(" ", 1)[0].rstrip(".")


def _section_title(head: str) -> str:
    cleaned = head.lstrip("§ ").strip()
    parts = cleaned.split(" ", 1)
    return parts[1].strip().rstrip(".") if len(parts) > 1 else ""


def build_citation(section: str, path: tuple[str, ...]) -> str:
    return f"12 CFR § {section}{format_path(path)}"


def build_node_id(section: str, path: tuple[str, ...]) -> str:
    return f"{section}{format_path(path)}"


def _compose_embed_text(node: RegNode, ancestors: list[str]) -> str:
    """Prefix ancestry so an isolated clause is still interpretable alone."""
    lineage = " > ".join(part for part in ancestors if part)
    heading = f"{node.heading}. " if node.heading else ""
    return f"{node.citation} — {lineage}\n{heading}{node.body}".strip()


@dataclass
class ParseResult:
    nodes: list[RegNode]
    root: ET.Element
    unresolved_markers: list[str]


def parse_section(
    element: ET.Element,
    *,
    part: str,
    subpart: str | None,
    subpart_heading: str,
    unresolved: list[str] | None = None,
) -> list[RegNode]:
    head = _text(element.find("HEAD")) if element.find("HEAD") is not None else ""
    section = element.get("N") or _section_number(head)
    section_heading = _section_title(head)
    node_type = DEFINITION if "definition" in section_heading.lower() else RULE

    nodes: list[RegNode] = []
    stack = HierarchyStack()
    # Heading text for each open path, used to build the ancestry prefix.
    heading_at: dict[tuple[str, ...], str] = {(): section_heading}

    root = RegNode(
        node_id=build_node_id(section, ()),
        part=part,
        section=section,
        path=(),
        citation=build_citation(section, ()),
        heading=section_heading,
        body="",
        node_type=node_type,
        depth=0,
        subpart=subpart,
        subpart_heading=subpart_heading,
        section_heading=section_heading,
    )
    root.embed_text = _compose_embed_text(root, [subpart_heading])
    nodes.append(root)

    last: RegNode | None = None

    # Flatten every paragraph into one segment stream first. The hierarchy
    # engine needs one marker of lookahead to resolve (h)-vs-romanette
    # ambiguity, and the next marker frequently lives in the following <P>.
    segments = [
        segment
        for paragraph in element.findall("P")
        if (raw := _text(paragraph))
        for segment in segment_paragraph(raw)
    ]
    marker_tokens = [segment.token for segment in segments if segment.token]
    marker_position = 0

    for segment in segments:
        if not segment.token:
            # Continuation prose: append to the node it belongs to.
            target = last or root
            target.body = f"{target.body} {segment.body}".strip()
            continue

        marker_position += 1
        next_token = (
            marker_tokens[marker_position]
            if marker_position < len(marker_tokens)
            else None
        )
        path = stack.push(segment.token, next_token)
        heading_at[path] = segment.heading
        ancestors = [subpart_heading, section_heading]
        for depth in range(1, len(path)):
            ancestors.append(heading_at.get(path[:depth], ""))

        node = RegNode(
            node_id=build_node_id(section, path),
            part=part,
            section=section,
            path=path,
            citation=build_citation(section, path),
            heading=segment.heading,
            body=segment.body,
            node_type=node_type,
            depth=len(path),
            subpart=subpart,
            subpart_heading=subpart_heading,
            section_heading=section_heading,
        )
        nodes.append(node)
        last = node

    for node in nodes:
        if node.depth:
            ancestors = [node.subpart_heading, node.section_heading]
            for depth in range(1, node.depth):
                ancestors.append(heading_at.get(node.path[:depth], ""))
            node.embed_text = _compose_embed_text(node, ancestors)
        node.xrefs = extract(f"{node.heading} {node.body}", section=node.section)

    if unresolved is not None:
        unresolved.extend(f"{section}:({token})" for token in stack.unresolved)

    return nodes


def parse_part(xml_path: str | Path) -> ParseResult:
    """Parse rule nodes from a part, keeping the root for the supplement pass."""
    root = ET.parse(xml_path).getroot()
    part = root.get("N") or ""

    nodes: list[RegNode] = []
    unresolved: list[str] = []

    for subpart in root.findall("DIV6"):
        subpart_heading = (
            _text(subpart.find("HEAD")) if subpart.find("HEAD") is not None else ""
        )
        for section in subpart.findall("DIV8"):
            nodes.extend(
                parse_section(
                    section,
                    part=part,
                    subpart=subpart.get("N"),
                    subpart_heading=subpart_heading,
                    unresolved=unresolved,
                )
            )

    # Sections occasionally sit directly under the part rather than a subpart.
    for section in root.findall("DIV8"):
        nodes.extend(
            parse_section(
                section,
                part=part,
                subpart=None,
                subpart_heading="",
                unresolved=unresolved,
            )
        )

    return ParseResult(nodes=nodes, root=root, unresolved_markers=unresolved)
