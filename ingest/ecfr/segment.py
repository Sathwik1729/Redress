"""Split a regulation paragraph into its structural segments.

A single <P> may open more than one level of the hierarchy:

    (b) Repeated or continuous telephone calls-(1) In general. In connection...

carries both (b) and (b)(1). Meanwhile the same text is full of markers that
are *references*, not structure:

    (iii) Placed to the persons described in § 1006.6(d)(1)(ii) through (vi).

Only the leading (iii) is structural. Confusing the two corrupts the citation
path, so the classifier below is deliberately conservative: a marker counts as
structure only in positions where structure is actually possible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MARKER_RE = re.compile(r"\(([a-zA-Z0-9]{1,5})\)")
EM_DASH = "—"

# Words that introduce a citation. A marker preceded by one of these is a
# reference to another provision, never the start of a new paragraph.
REFERENCE_LEAD_RE = re.compile(
    r"(?:paragraphs?|subparagraphs?|clauses?|sections?|subparts?|§{1,2}|"
    r"appendix|comment|item)\s*[\w.—-]*\s*\Z",
    re.IGNORECASE,
)

# A heading runs from the marker to the first sentence break or em dash. Longer
# than this and it is prose, not a heading.
MAX_HEADING_CHARS = 110


@dataclass
class Segment:
    token: str
    heading: str
    body: str


def _is_structural(text: str, match: re.Match, previous_end: int | None) -> bool:
    start = match.start()

    if start == 0:
        return True

    # Chained markers -- "(a)(1) In general." -- but only if the run began with
    # a structural marker. "(d)(1)(ii)" inside a citation must stay inline.
    if previous_end is not None and start == previous_end:
        return True

    preceding = text[:start]

    if preceding.endswith(EM_DASH) or preceding.endswith("--"):
        return True

    if re.search(r"[.;:]\s+\Z", preceding):
        return not REFERENCE_LEAD_RE.search(preceding)

    return False


def structural_markers(text: str) -> list[re.Match]:
    """Marker matches that open a new node, in document order."""
    found: list[re.Match] = []
    previous_structural_end: int | None = None

    for match in MARKER_RE.finditer(text):
        if _is_structural(text, match, previous_structural_end):
            found.append(match)
            previous_structural_end = match.end()
        elif previous_structural_end is not None and match.start() == previous_structural_end:
            # Break the chain: an inline marker abutting a structural one ends
            # the run so later references cannot inherit structural status.
            previous_structural_end = None

    return found


def _split_heading(text: str) -> tuple[str, str]:
    """Separate a leading italic-style heading from the body that follows."""
    stripped = text.strip()
    if not stripped:
        return "", ""

    dash = stripped.find(EM_DASH)
    if 0 < dash <= MAX_HEADING_CHARS:
        return stripped[:dash].strip(), stripped[dash + 1:].strip()

    sentence = re.search(r"\.\s+", stripped)
    if sentence and sentence.start() <= MAX_HEADING_CHARS:
        head = stripped[: sentence.start()].strip()
        # Headings are short noun phrases; sentences are not. The giveaway is
        # that a heading has no internal sentence punctuation and does not read
        # as a clause with a verb subject like "A debt collector must".
        if len(head.split()) <= 14 and not re.search(r"\bmust\b|\bmay\b|\bmeans\b", head):
            return head, stripped[sentence.end():].strip()

    return "", stripped


def segment_paragraph(text: str) -> list[Segment]:
    """Split one <P> into one Segment per structural marker it opens.

    Text with no leading marker yields a single Segment with an empty token --
    continuation prose that belongs to whatever node preceded it.
    """
    text = " ".join(text.split())
    if not text:
        return []

    markers = structural_markers(text)
    if not markers or markers[0].start() != 0:
        return [Segment(token="", heading="", body=text)]

    segments: list[Segment] = []
    for index, match in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        chunk = text[match.end():end].strip()
        chunk = chunk.lstrip(EM_DASH).strip()
        heading, body = _split_heading(chunk)
        segments.append(Segment(token=match.group(1), heading=heading, body=body))

    return segments
