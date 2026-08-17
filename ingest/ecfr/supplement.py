"""Parse Supplement I -- the CFPB's Official Interpretations -- and bind each
comment to the rule it construes.

The commentary is binding and usually contains the concrete example that
actually answers a consumer's question, while the rule states the requirement
in the abstract. Retrieval needs both, labelled, which means the rule<->comment
edge has to be a real foreign key rather than something inferred at query time.

Anchors come in exactly three shapes, verified against all 134 headings in
Part 1006:

    Section 1006.2—Definitions        -> 1006.2
    2(b) Attempt To Communicate       -> 1006.2(b)
    Paragraph 6(a)(1)                 -> 1006.6(a)(1)
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from .parse import INTERPRETATION, RegNode, build_citation
from .xref import extract

# Three variants of the same anchor across parts: the word "Section" or a bare
# "§" (Part 1024 Subpart C), and an em dash or a plain space before the title
# ("Section 1026.61 Hybrid Prepaid-Credit Cards").
SECTION_ANCHOR_RE = re.compile(
    r"^(?:Section|§)\s*(\d{3,4}\.\d+)\s*(?:[—-]\s*)?(.*)$"
)
# "Paragraph 6(a)(1)" and the plural "Paragraphs 4(b)(7) and (b)(8)", where the
# second reference abbreviates away the section number.
PARAGRAPH_ANCHOR_RE = re.compile(
    r"^Paragraphs?\s+(\d+)\((?P<rest>[a-zA-Z0-9)(]+)\)(?P<extra>.*)$"
)
# Title is optional -- Part 1026 has bare anchors such as "52(b)(3)(i)".
SHORTHAND_ANCHOR_RE = re.compile(
    r"^(\d+)\((?P<rest>[a-zA-Z0-9)(]+)\)\s*(?P<title>.*)$"
)
# An HD3 that is really a comment sub-item or a transitional banner, not an
# anchor. Clearing the current anchor on these would strand the comments that
# follow, which still interpret the same provision.
NON_ANCHOR_RE = re.compile(
    r"^(?:for\s|effective\s|[ivxlcdm]{1,4}\.\s|\d+\.\s)",
    re.IGNORECASE,
)
# Dividers that end the current anchor's scope entirely.
BANNER_RE = re.compile(r"^(?:subpart\b|appendix(?:es)?\b|introduction\b)", re.IGNORECASE)
COMMENT_START_RE = re.compile(r"^(\d{1,2})\.\s+(.*)$", re.DOTALL)
SUBITEM_START_RE = re.compile(r"^([ivxlcdm]{1,5}|[A-Z])\.\s+", re.IGNORECASE)


@dataclass
class Anchor:
    """A resolved commentary heading: which provision the comments below it
    interpret."""

    target: str          # "1006.6(a)(1)"
    section: str         # "1006.6"
    path: tuple[str, ...]
    title: str
    raw: str


@dataclass
class Comment:
    comment_id: str      # "1006.6(a)(1)-1"
    target: str
    number: str
    heading: str
    body: str
    anchor_title: str
    raw_anchor: str
    resolved: bool = False
    xrefs: list = field(default_factory=list)


def _text(element: ET.Element) -> str:
    return " ".join("".join(element.itertext()).split())


# A paragraph that is really an anchor: a bare "38(a)(3)(i) Date issued." with
# no comment number in front of it. Deliberately strict -- comment prose often
# opens with a citation, and misreading one as an anchor would silently
# re-parent every comment that follows.
INLINE_ANCHOR_RE = re.compile(r"^\d{1,3}\((?:[a-zA-Z0-9]{1,4}\)\(?){1,6}\s*[A-Z][^.]{0,70}\.?$")
MAX_INLINE_ANCHOR_CHARS = 90


def _is_inline_anchor(text: str) -> bool:
    if len(text) > MAX_INLINE_ANCHOR_CHARS:
        return False
    # "1. Applicable date..." and "i. Principal reduction..." are comments.
    if COMMENT_START_RE.match(text) or SUBITEM_START_RE.match(text):
        return False
    # One sentence at most; a real anchor is a heading, not prose.
    if text.count(". ") > 0:
        return False
    return bool(INLINE_ANCHOR_RE.match(text))


def _split_tokens(rest: str) -> tuple[str, ...]:
    """'a)(1' -> ('a', '1')  -- the inside of a chained marker run."""
    return tuple(token for token in re.split(r"\)\(", rest) if token)


def parse_anchor(heading: str, part: str) -> Anchor | None:
    heading = heading.strip()

    match = SECTION_ANCHOR_RE.match(heading)
    if match:
        return Anchor(
            target=match.group(1),
            section=match.group(1),
            path=(),
            title=match.group(2).strip(),
            raw=heading,
        )

    match = PARAGRAPH_ANCHOR_RE.match(heading)
    if match:
        section = f"{part.split('.')[0]}.{match.group(1)}"
        path = _split_tokens(match.group("rest"))
        # "Paragraphs 4(b)(7) and (b)(8)": anchor on the first. The comments
        # below discuss both, and both are reachable through the xref graph.
        return Anchor(
            target=f"{section}{''.join(f'({t})' for t in path)}",
            section=section,
            path=path,
            title=match.group("extra").strip(" —-"),
            raw=heading,
        )

    match = SHORTHAND_ANCHOR_RE.match(heading)
    if match:
        section = f"{part.split('.')[0]}.{match.group(1)}"
        path = _split_tokens(match.group("rest"))
        return Anchor(
            target=f"{section}{''.join(f'({t})' for t in path)}",
            section=section,
            path=path,
            title=match.group("title").strip(),
            raw=heading,
        )

    return None


def parse_supplement(root: ET.Element, *, part: str) -> tuple[list[Comment], list[str]]:
    """Returns (comments, headings that could not be read as anchors)."""
    supplement = None
    for appendix in root.findall(".//DIV9"):
        if "Supplement I" in (appendix.get("N") or ""):
            supplement = appendix
            break
    if supplement is None:
        return [], []

    comments: list[Comment] = []
    unparsed: list[str] = []
    anchor: Anchor | None = None
    current: Comment | None = None

    for child in supplement:
        if child.tag in ("HD1", "HD2", "HD3"):
            # Heading *level* is not reliable across parts: Part 1006 anchors on
            # HD3, Part 1024 anchors on HD2 and uses HD3 only twice. Dispatching
            # on the tag silently discarded 437 of Reg X's comment paragraphs.
            # What identifies an anchor is its text, so try to parse every
            # heading and let content decide.
            heading = _text(child)
            parsed = parse_anchor(heading, part)
            if parsed is not None:
                anchor = parsed
                current = None
            elif BANNER_RE.match(heading):
                # Structural divider -- a subpart or the Introduction block.
                # Comments under it belong to no provision.
                anchor = None
                current = None
            elif NON_ANCHOR_RE.match(heading):
                # A date-scoped divider ("For applications received on or after
                # July 18, 2015") or a stray comment sub-item. Not an anchor,
                # and not a reason to drop the one in force -- the comments
                # beneath still construe the same provision.
                pass
            else:
                unparsed.append(heading)
                anchor = None
                current = None
            continue

        if child.tag != "P":
            continue

        body = _text(child)

        # Reg Z carries most of its paragraph anchors in <P> elements rather
        # than headings:
        #
        #     <P> 38(a)(3)(i) Date issued.
        #     <P> 1. Applicable date. For general guidance ...
        #
        # Read as prose, the anchor line is swallowed and every comment beneath
        # it is attributed to the enclosing section instead of the paragraph.
        # Numbering restarts under each unrecognised anchor, so comment ids
        # collide -- 1026.38-1 occurred 98 times, and the collisions silently
        # dropped 1,162 comments at load.
        if _is_inline_anchor(body):
            parsed = parse_anchor(body.rstrip("."), part)
            if parsed is not None:
                anchor = parsed
                current = None
                continue

        if anchor is None:
            continue

        match = COMMENT_START_RE.match(body)

        if match:
            number, remainder = match.group(1), match.group(2)
            heading = ""
            sentence = re.match(r"([^.]{1,80})\.\s+(.*)$", remainder, re.DOTALL)
            if sentence and len(sentence.group(1).split()) <= 10:
                heading, remainder = sentence.group(1).strip(), sentence.group(2)

            current = Comment(
                comment_id=f"{anchor.target}-{number}",
                target=anchor.target,
                number=number,
                heading=heading,
                body=remainder.strip(),
                anchor_title=anchor.title,
                raw_anchor=anchor.raw,
            )
            comments.append(current)
        elif current is not None:
            # Sub-item (i., ii., A.) or continuation prose.
            current.body = f"{current.body}\n{body}".strip()

    for comment in comments:
        comment.xrefs = extract(comment.body, section=comment.target.split("(")[0])

    return comments, unparsed


def to_nodes(
    comments: list[Comment], rule_index: dict[str, RegNode], *, part: str
) -> tuple[list[RegNode], list[Comment]]:
    """Turn comments into RegNodes, binding interprets -> rule node_id.

    Returns (nodes, comments whose target does not exist). An unresolved target
    means the anchor parser missed a paragraph shape -- worth surfacing loudly
    rather than discovering later through bad retrieval.
    """
    nodes: list[RegNode] = []
    orphans: list[Comment] = []

    for comment in comments:
        target = rule_index.get(comment.target)
        if target is None:
            orphans.append(comment)
        else:
            comment.resolved = True

        citation = f"Comment {comment.comment_id}"
        lineage = comment.anchor_title or (target.heading if target else "")
        heading = comment.heading or lineage
        interpreted = build_citation(
            comment.target.split("(")[0],
            tuple(re.findall(r"\(([a-zA-Z0-9]{1,4})\)", comment.target)),
        )

        node = RegNode(
            node_id=comment.comment_id,
            part=part,
            section=comment.target.split("(")[0],
            path=tuple(re.findall(r"\(([a-zA-Z0-9]{1,4})\)", comment.target)),
            citation=citation,
            heading=heading,
            body=comment.body,
            node_type=INTERPRETATION,
            depth=len(re.findall(r"\(", comment.target)),
            section_heading=target.section_heading if target else "",
            subpart=target.subpart if target else None,
            subpart_heading=target.subpart_heading if target else "",
            interprets=comment.target if target else None,
            comment_number=comment.number,
            xrefs=comment.xrefs,
        )
        node.embed_text = (
            f"{citation} — Official Interpretation of {interpreted}\n"
            f"{lineage}. {heading}. {comment.body}".strip()
        )
        nodes.append(node)

    return nodes, orphans
