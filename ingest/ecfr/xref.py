"""Extract cross-references from regulation text.

Three kinds matter, and they resolve differently:

  absolute     "§ 1006.6(d)(1)(ii)"          -> another node, fully specified
  relative     "paragraph (b)(3) of this section" -> a node in the same section
  statutory    "FDCPA section 806(5)"        -> outside the CFR; recorded, not resolved

The relative form is the common one and the reason a bare regex over "§" is not
enough: most of the internal structure of a regulation is wired together with
phrases that only make sense relative to the citing paragraph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ABSOLUTE_RE = re.compile(r"§+\s*(\d{3,4}\.\d+)((?:\([a-zA-Z0-9]{1,4}\))*)")
RELATIVE_RE = re.compile(
    r"\bparagraphs?\s+((?:\([a-zA-Z0-9]{1,4}\))+)"
    r"(?:\s*(through|to|and|or)\s*((?:\([a-zA-Z0-9]{1,4}\))+))?"
    r"\s+of\s+this\s+section",
    re.IGNORECASE,
)
TOKEN_RE = re.compile(r"\(([a-zA-Z0-9]{1,4})\)")
STATUTORY_RE = re.compile(
    r"\b(FDCPA|FCRA|TILA|RESPA|ECOA|EFTA)\s+section\s+(\d+[A-Za-z]?)"
    r"((?:\([a-zA-Z0-9]{1,4}\))*)",
    re.IGNORECASE,
)

ABSOLUTE = "absolute"
RELATIVE = "relative"
STATUTORY = "statutory"


@dataclass(frozen=True)
class Xref:
    kind: str
    target: str
    raw: str


def _align(base: tuple[str, ...], tail: tuple[str, ...]) -> tuple[str, ...]:
    """Resolve an abbreviated second endpoint against the first.

    "paragraphs (c)(4)(i) and (ii) of this section" names (c)(4)(i) and
    (c)(4)(ii) -- the "(ii)" is a suffix that replaces the trailing components
    of its sibling, not a path from the top of the section. Reading it literally
    produces a target like 1006.34(ii), which resolves to nothing.
    """
    if len(tail) >= len(base):
        return tail
    # "(c)(2)(viii) or (c)(5)" -- the second endpoint restates the top-level
    # token, so it is a complete path that merely happens to be shorter, not a
    # suffix. Aligning it would yield the nonsense target (c)(c)(5).
    if len(tail) >= 2 and tail[0] == base[0]:
        return tail
    return base[: len(base) - len(tail)] + tail


def _expand_range(start: tuple[str, ...], end: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Enumerate siblings for "(c)(2)(vi) through (viii)".

    A range cites every provision between its endpoints, and retrieval should
    pull all of them, not just the two that happen to be written down.
    """
    if len(start) != len(end) or start[:-1] != end[:-1]:
        return [start, end]

    from .markers import first_token, kinds_for, successor

    shared_kinds = set(kinds_for(start[-1])) & set(kinds_for(end[-1]))
    if not shared_kinds:
        return [start, end]
    # Prefer the reading that actually gets from start to end.
    for kind in sorted(shared_kinds):
        walk, token, guard = [], start[-1], 0
        while guard < 40:
            walk.append(start[:-1] + (token,))
            if token == end[-1]:
                return walk
            try:
                token = successor(kind, token)
            except (ValueError, KeyError):
                break
            guard += 1
    return [start, end]


def extract(text: str, *, section: str) -> list[Xref]:
    """Cross-references in `text`, with relative ones resolved against `section`."""
    refs: list[Xref] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, target: str, raw: str) -> None:
        key = (kind, target)
        if key not in seen:
            seen.add(key)
            refs.append(Xref(kind=kind, target=target, raw=raw.strip()))

    for match in ABSOLUTE_RE.finditer(text):
        add(ABSOLUTE, f"{match.group(1)}{match.group(2)}", match.group(0))

    for match in RELATIVE_RE.finditer(text):
        start = tuple(TOKEN_RE.findall(match.group(1)))
        connector = (match.group(2) or "").lower()
        end_raw = match.group(3)

        paths = [start]
        if end_raw:
            end = _align(start, tuple(TOKEN_RE.findall(end_raw)))
            paths = _expand_range(start, end) if connector in ("through", "to") else [start, end]

        for path in paths:
            target = section + "".join(f"({token})" for token in path)
            add(RELATIVE, target, match.group(0))

    for match in STATUTORY_RE.finditer(text):
        statute = match.group(1).upper()
        add(STATUTORY, f"{statute} {match.group(2)}{match.group(3)}", match.group(0))

    return refs
