"""Parser tests.

Every case below is either a shape verified against the real Part 1006 XML or a
bug that actually occurred during development. The regression cases are marked;
they are the ones worth keeping forever, because each represents a silent
corruption -- a citation that points at the wrong provision while looking
perfectly well-formed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from ecfr.markers import HierarchyStack, format_path, is_roman, successor
from ecfr.parse import parse_part
from ecfr.segment import segment_paragraph, structural_markers
from ecfr.supplement import parse_anchor, parse_supplement, to_nodes
from ecfr.xref import ABSOLUTE, RELATIVE, STATUTORY, extract

DATA = Path(__file__).parent.parent / "data" / "title-12-part-1006.xml"


def push_all(tokens: list[str]) -> list[str]:
    """Feed a marker stream through the stack with lookahead, as the parser does."""
    stack = HierarchyStack()
    out = []
    for index, token in enumerate(tokens):
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        out.append(format_path(stack.push(token, following)))
    return out


# ---------------------------------------------------------------- markers


def test_roman_detection():
    assert is_roman("i") and is_roman("iv") and is_roman("viii")
    assert not is_roman("j") and not is_roman("iiii")


def test_successor_by_kind():
    assert successor("alpha_lower", "h") == "i"
    assert successor("digit", "9") == "10"
    assert successor("roman_lower", "viii") == "ix"
    assert successor("alpha_upper", "C") == "D"


def test_simple_nesting():
    assert push_all(["a", "b", "1", "2", "i", "ii"]) == [
        "(a)", "(b)", "(b)(1)", "(b)(2)", "(b)(2)(i)", "(b)(2)(ii)",
    ]


def test_pop_back_to_shallower_level():
    assert push_all(["a", "1", "i", "ii", "2", "b"])[-2:] == ["(a)(2)", "(b)"]


@pytest.mark.parametrize(
    "tokens,expected_last",
    [
        # REGRESSION: (i) after (h) is ambiguous -- ninth letter or first
        # romanette. Lookahead on (ii) proves romanette.
        (["g", "h", "1", "i", "ii"], "(h)(1)(ii)"),
        # ...and lookahead on (j) proves it was the ninth letter.
        (["g", "h", "1", "i", "j"], "(j)"),
    ],
)
def test_h_versus_romanette_ambiguity(tokens, expected_last):
    assert push_all(tokens)[-1] == expected_last


def test_romanette_run_after_h_is_fully_placed():
    """REGRESSION: § 1006.14(h)(2)(i)-(iii) was flattening to (i), then losing
    (ii) and (iii) entirely because the stack had no level-3 frame to continue."""
    paths = push_all(["h", "1", "2", "i", "ii", "iii"])
    assert paths[-3:] == ["(h)(2)(i)", "(h)(2)(ii)", "(h)(2)(iii)"]


def test_digit_continues_inner_level_not_outer():
    """REGRESSION: (5) after (d)(4)(ii)(C)(4) succeeds a digit at level 2 and a
    digit at level 5 equally well. Reading it shallow truncated the path to
    (d)(5) and corrupted every marker that followed.

    The stream mirrors § 1006.6(d) and starts at (a) on purpose: markers are
    resolved against the frames already open, so a section must be fed from its
    beginning. Several letters -- c, d, i, l, m, v, x -- are also roman
    numerals, and only the run that precedes them settles which they are.
    """
    tokens = ["a", "b", "c", "d",              # (d)
              "1", "2", "3", "4",              # (d)(4)
              "i", "ii",                       # (d)(4)(ii)
              "A", "B", "C",                   # (d)(4)(ii)(C)
              "1", "2", "3", "4", "5",         # (d)(4)(ii)(C)(5)
              "D", "E", "iii"]
    paths = push_all(tokens)
    assert paths[-4] == "(d)(4)(ii)(C)(5)"
    assert paths[-3] == "(d)(4)(ii)(D)"
    assert paths[-1] == "(d)(4)(iii)"


def test_no_unplaced_markers_on_clean_stream():
    stack = HierarchyStack()
    for token in ["a", "1", "i", "A", "B", "ii", "2", "b"]:
        stack.push(token)
    assert stack.unresolved == []


# ---------------------------------------------------------------- segmentation


def test_leading_marker_only():
    segments = segment_paragraph("(a) In general. A debt collector must not engage.")
    assert len(segments) == 1
    assert segments[0].token == "a"
    assert segments[0].heading == "In general"
    assert segments[0].body.startswith("A debt collector")


def test_em_dash_opens_a_second_level_in_one_paragraph():
    text = (
        "(b) Repeated or continuous telephone calls—(1) In general. "
        "In connection with the collection of a debt, a debt collector must not."
    )
    segments = segment_paragraph(text)
    assert [s.token for s in segments] == ["b", "1"]
    assert segments[0].heading == "Repeated or continuous telephone calls"
    assert segments[1].heading == "In general"


def test_sentence_break_opens_a_nested_marker():
    text = (
        "(2) Telephone call frequencies; presumptions of compliance. "
        "(i) Subject to the exclusions in paragraph (b)(3) of this section."
    )
    assert [s.token for s in segment_paragraph(text)] == ["2", "i"]


def test_citation_markers_are_not_structural():
    """REGRESSION: '§ 1006.6(d)(1)(ii) through (vi)' must contribute exactly one
    structural marker -- the leading (iii) -- not five."""
    text = "(iii) Placed to the persons described in § 1006.6(d)(1)(ii) through (vi)."
    segments = segment_paragraph(text)
    assert len(segments) == 1
    assert segments[0].token == "iii"


def test_paragraph_reference_is_not_structural():
    text = "(3) Certain calls excluded. Calls described in paragraph (b)(2) of this section."
    assert [s.token for s in segment_paragraph(text)] == ["3"]


def test_unmarked_prose_is_a_continuation():
    segments = segment_paragraph("The date of the telephone conversation counts as day one.")
    assert len(segments) == 1 and segments[0].token == ""


def test_structural_marker_count_on_dense_reference():
    text = "(A) More than seven times within seven consecutive days as in § 1006.14(b)(2)(i)."
    assert len(structural_markers(text)) == 1


# ---------------------------------------------------------------- xrefs


def test_absolute_reference():
    refs = extract("described in § 1006.6(d)(1)(ii).", section="1006.14")
    assert any(r.kind == ABSOLUTE and r.target == "1006.6(d)(1)(ii)" for r in refs)


def test_relative_reference_resolves_against_its_own_section():
    refs = extract("in paragraph (b)(3) of this section", section="1006.14")
    assert any(r.kind == RELATIVE and r.target == "1006.14(b)(3)" for r in refs)


def test_abbreviated_second_endpoint_is_aligned():
    """REGRESSION: '(c)(4)(i) and (ii)' means (c)(4)(ii), not a top-level (ii)."""
    refs = extract("in paragraphs (c)(4)(i) and (ii) of this section", section="1006.34")
    targets = {r.target for r in refs}
    assert "1006.34(c)(4)(i)" in targets
    assert "1006.34(c)(4)(ii)" in targets
    assert "1006.34(ii)" not in targets


def test_restated_endpoint_is_treated_as_absolute():
    """REGRESSION: '(c)(2)(viii) or (c)(5)' -- the second restates the top-level
    token, so it is a full path; aligning it produced (c)(c)(5)."""
    refs = extract("in paragraph (c)(2)(viii) or (c)(5) of this section", section="1006.34")
    targets = {r.target for r in refs}
    assert "1006.34(c)(5)" in targets
    assert "1006.34(c)(c)(5)" not in targets


def test_range_is_expanded_to_every_member():
    refs = extract("in paragraphs (c)(2)(vi) through (viii) of this section", section="1006.34")
    targets = {r.target for r in refs}
    assert targets >= {
        "1006.34(c)(2)(vi)",
        "1006.34(c)(2)(vii)",
        "1006.34(c)(2)(viii)",
    }


def test_statutory_reference_is_recorded_but_not_a_cfr_target():
    refs = extract("violates FDCPA section 806(5).", section="1006.14")
    assert any(r.kind == STATUTORY and r.target == "FDCPA 806(5)" for r in refs)


# ---------------------------------------------------------------- supplement


@pytest.mark.parametrize(
    "heading,expected",
    [
        ("Section 1006.2—Definitions", "1006.2"),
        ("2(b) Attempt To Communicate", "1006.2(b)"),
        ("Paragraph 6(a)(1)", "1006.6(a)(1)"),
        ("2(j)(1) Required Content", "1006.2(j)(1)"),
        ("6(d)(4)(iii) Procedures Based on Communication", "1006.6(d)(4)(iii)"),
    ],
)
def test_part_1006_anchor_shapes(heading, expected):
    anchor = parse_anchor(heading, "1006.0")
    assert anchor is not None and anchor.target == expected


@pytest.mark.parametrize(
    "heading,part,expected",
    [
        # REGRESSION: shapes that only appear outside Part 1006, each of which
        # silently dropped a block of commentary before being handled.
        ("§ 1024.35—Error Resolution Procedures", "1024.0", "1024.35"),   # § form
        ("Section 1026.61 Hybrid Prepaid-Credit Cards", "1026.0", "1026.61"),  # space
        ("52(b)(3)(i)", "1026.0", "1026.52(b)(3)(i)"),                    # no title
        ("Paragraphs 4(b)(7) and (b)(8)", "1026.0", "1026.4(b)(7)"),      # plural
        ("Paragraph 5(c)(1).", "1024.0", "1024.5(c)(1)"),                 # trailing dot
    ],
)
def test_anchor_shapes_from_other_parts(heading, part, expected):
    anchor = parse_anchor(heading, part)
    assert anchor is not None and anchor.target == expected


def test_subpart_banner_is_not_an_anchor():
    assert parse_anchor("Subpart D—Miscellaneous", "1006.0") is None


# ---------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def parsed():
    if not DATA.exists():
        pytest.skip(f"{DATA} not fetched; run fetch.py")
    result = parse_part(DATA)
    index = {node.node_id: node for node in result.nodes}
    comments, unparsed = parse_supplement(result.root, part="1006.0")
    nodes, orphans = to_nodes(comments, index, part="1006")
    return result, index, comments, unparsed, nodes, orphans


def test_every_marker_is_placed(parsed):
    result, *_ = parsed
    assert result.unresolved_markers == []


def test_all_fifteen_sections_parse(parsed):
    result, *_ = parsed
    assert len({node.section for node in result.nodes}) == 15


def test_citation_round_trips_to_the_right_provision(parsed):
    _, index, *_ = parsed
    node = index["1006.14(b)(2)(i)"]
    assert node.citation == "12 CFR § 1006.14(b)(2)(i)"
    assert "seven times within seven consecutive days" in node.body.lower() or \
           "presumed to comply" in node.body.lower()


def test_ancestry_is_prefixed_for_embedding(parsed):
    _, index, *_ = parsed
    node = index["1006.14(b)(2)(i)"]
    assert "1006.14" in node.embed_text
    assert "Harassing" in node.embed_text          # section heading
    assert "Subpart B" in node.embed_text          # subpart heading


def test_every_anchor_parses(parsed):
    *_, unparsed, _, _ = parsed
    assert unparsed == []


def test_every_comment_binds_to_a_real_rule(parsed):
    *_, orphans = parsed
    assert orphans == []


def test_interpretation_edge_points_at_an_existing_node(parsed):
    _, index, _, _, comment_nodes, _ = parsed
    bound = [n for n in comment_nodes if n.interprets]
    assert len(bound) == len(comment_nodes)
    assert all(node.interprets in index for node in bound)


@pytest.mark.parametrize(
    "node_id",
    [
        "1006.6(d)(4)(ii)(C)(5)",   # level 5, the deep-digit regression
        "1006.6(d)(4)(ii)(D)",
        "1006.6(d)(4)(iii)",
        "1006.6(d)(5)(i)",
        "1006.14(h)(2)(iii)",       # the (h)-vs-romanette regression
    ],
)
def test_provisions_that_previously_vanished_are_present(parsed, node_id):
    """Each of these was silently absent or misfiled before the hierarchy fixes,
    and each is the target of a real Official Interpretation."""
    _, index, *_ = parsed
    assert node_id in index
    assert index[node_id].body


def test_internal_xrefs_almost_all_resolve(parsed):
    result, index, *_ = parsed
    internal = [
        ref
        for node in result.nodes
        for ref in node.xrefs
        if ref.kind in (ABSOLUTE, RELATIVE)
    ]
    resolved = sum(1 for ref in internal if ref.target in index)
    assert resolved / len(internal) >= 0.99
