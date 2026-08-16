"""Rebuild CFR paragraph hierarchy from a flat stream of markers.

eCFR ships regulation text as a flat list of sibling <P> elements. The tree
structure exists only in the leading markers -- (a), (1), (i), (A) -- and the
path through that tree *is* the citation, so losing it loses the product.

The hard part is that markers are ambiguous. "(i)" is both the ninth lowercase
letter (level 1) and the first lowercase roman numeral (level 3); "(v)" and
"(x)" have the same problem. Disambiguation is contextual: a marker resolves to
whichever level makes it either the successor of an open frame or the first
child of the current deepest frame.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# CFR nesting order, which cycles: (a) -> (1) -> (i) -> (A) -> (1) -> (i) -> (A)
ALPHA_LOWER = "alpha_lower"
DIGIT = "digit"
ROMAN_LOWER = "roman_lower"
ALPHA_UPPER = "alpha_upper"
ROMAN_UPPER = "roman_upper"

# The CFR hierarchy cycles rather than terminating: (a) (1) (i) (A) (1) (i) (A).
# Every kind can therefore appear at more than one depth, and a marker's level
# is only determined by which frames are currently open. Modelling each kind at
# a single fixed depth makes deep provisions such as § 1026.36(f)(3)(ii)(A)(1)(i)
# collapse back onto level 3, where they collide with an existing paragraph and
# strand everything that follows.
LEVELS_FOR = {
    ALPHA_LOWER: (1,),
    DIGIT: (2, 5),
    ROMAN_LOWER: (3, 6),
    ALPHA_UPPER: (4, 7),
    ROMAN_UPPER: (8,),
}


def levels_for(kind: str) -> tuple[int, ...]:
    return LEVELS_FOR[kind]

_ROMAN_UNITS = [
    (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"),
    (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
]
_ROMAN_RE = re.compile(
    r"(?=[ivxlcdm])m*(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})\Z",
    re.IGNORECASE,
)


def _to_roman(n: int) -> str:
    out = []
    for value, glyph in _ROMAN_UNITS:
        while n >= value:
            out.append(glyph)
            n -= value
    return "".join(out)


def _from_roman(token: str) -> int:
    values = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
    total, highest = 0, 0
    for char in reversed(token.lower()):
        value = values[char]
        total += -value if value < highest else value
        highest = max(highest, value)
    return total


def is_roman(token: str) -> bool:
    return bool(token) and bool(_ROMAN_RE.match(token))


def kinds_for(token: str) -> list[str]:
    """Every marker kind this token could plausibly be, deepest-first ties aside."""
    kinds = []
    if re.fullmatch(r"[a-z]|([a-z])\1{1,2}", token):
        kinds.append(ALPHA_LOWER)
    if re.fullmatch(r"\d{1,3}", token):
        kinds.append(DIGIT)
    if re.fullmatch(r"[ivxlcdm]{1,7}", token) and is_roman(token):
        kinds.append(ROMAN_LOWER)
    if re.fullmatch(r"[A-Z]|([A-Z])\1{1,2}", token):
        kinds.append(ALPHA_UPPER)
    if re.fullmatch(r"[IVXLCDM]{1,7}", token) and is_roman(token):
        kinds.append(ROMAN_UPPER)
    return kinds


def first_token(kind: str) -> str:
    return {
        ALPHA_LOWER: "a",
        DIGIT: "1",
        ROMAN_LOWER: "i",
        ALPHA_UPPER: "A",
        ROMAN_UPPER: "I",
    }[kind]


def _next_letter(token: str) -> str:
    """(a)->(b), and after (z) the CFR continues (aa), (bb), (cc)."""
    letter, width = token[0], len(token)
    if letter in ("z", "Z"):
        base = "a" if letter == "z" else "A"
        return base * (width + 1)
    return chr(ord(letter) + 1) * width


def successor(kind: str, token: str) -> str:
    if kind in (ALPHA_LOWER, ALPHA_UPPER):
        return _next_letter(token)
    if kind == DIGIT:
        return str(int(token) + 1)
    if kind == ROMAN_LOWER:
        return _to_roman(_from_roman(token) + 1)
    if kind == ROMAN_UPPER:
        return _to_roman(_from_roman(token) + 1).upper()
    raise ValueError(kind)


@dataclass
class Frame:
    level: int
    kind: str
    token: str


class HierarchyStack:
    """Consumes markers in document order and yields the full path for each."""

    def __init__(self) -> None:
        self.frames: list[Frame] = []
        self.unresolved: list[str] = []

    @property
    def depth(self) -> int:
        return self.frames[-1].level if self.frames else 0

    def _frame_at(self, level: int) -> Frame | None:
        for frame in self.frames:
            if frame.level == level:
                return frame
        return None

    def _score(self, token: str, level: int, kind: str) -> float:
        """How well does reading `token` as (level, kind) fit the open stack?

        3 -- continues an open level (the common case: (a) then (b))
        2 -- opens the next level down with its first marker ((a) then (1))
        1 -- opens a deeper level out of order, or restarts a level
        0 -- implausible
        """
        frame = self._frame_at(level)
        if frame is not None and frame.kind == kind:
            if successor(kind, frame.token) == token:
                return 3
            # A repeated or out-of-order marker at a live level: a restart,
            # which happens where a section reuses (1) under a new (b).
            return 1 if token == first_token(kind) else 0.5
        if frame is None and token == first_token(kind):
            return 2 if level == self.depth + 1 else 1
        return 0

    def _readings(self, token: str) -> list[tuple[float, int, str]]:
        readings = []
        for kind in kinds_for(token):
            for level in levels_for(kind):
                readings.append((self._score(token, level, kind), level, kind))
        return readings

    def _with(self, level: int, kind: str, token: str) -> "HierarchyStack":
        trial = HierarchyStack()
        trial.frames = [f for f in self.frames if f.level < level]
        trial.frames.append(Frame(level=level, kind=kind, token=token))
        return trial

    def push(self, token: str, next_token: str | None = None) -> tuple[str, ...]:
        """Place `token` in the hierarchy, using one marker of lookahead.

        Lookahead is not an optimisation, it is required for correctness. After
        paragraph (h), a bare "(i)" is genuinely ambiguous: it is either
        paragraph (i), the ninth, or romanette (i), the first sub-sub-item. Both
        readings are legal CFR and the left context cannot separate them. Only
        what comes next can -- "(ii)" proves romanette, "(j)" proves paragraph.

        So each reading is applied to a trial stack and asked how well it
        explains the following marker; the reading that makes its successor fit
        wins.
        """
        readings = self._readings(token)

        if not readings:
            self.unresolved.append(token)
            level, kind = max(self.depth, 1), ALPHA_LOWER
        elif next_token is not None and len(readings) > 1:
            ranked = []
            for score, level, kind in readings:
                trial = self._with(level, kind, token)
                lookahead = max(
                    (
                        trial._score(next_token, next_level, next_kind)
                        for next_kind in kinds_for(next_token)
                        for next_level in levels_for(next_kind)
                    ),
                    default=0.0,
                )
                ranked.append((score + lookahead, level, kind))
            _, level, kind = max(ranked, key=lambda r: (r[0], r[1]))
        else:
            # No lookahead available. Prefer the better fit, and on ties the
            # deeper reading -- nested lists exhaust innermost first, so the
            # open inner frame is the one being continued.
            best = max(readings, key=lambda r: (r[0], r[1]))
            if best[0] == 0:
                self.unresolved.append(token)
            _, level, kind = best

        self.frames = [f for f in self.frames if f.level < level]
        self.frames.append(Frame(level=level, kind=kind, token=token))
        return tuple(f.token for f in self.frames)


def format_path(path: tuple[str, ...]) -> str:
    """('b', '2', 'i') -> '(b)(2)(i)'"""
    return "".join(f"({token})" for token in path)
