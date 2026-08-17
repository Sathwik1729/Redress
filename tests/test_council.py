"""Council tests.

Two of these encode the Phase 4 exit criteria from the design doc: every
rendered citation resolves to a real corpus row, and a deliberately broken agent
degrades without fabricating. The rest are the small-model failure modes that
actually occurred while building it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from council import agents, brief  # noqa: E402
from council.ledger import Entry, Ledger  # noqa: E402
from council.orchestrate import CouncilRun, _adjust_confidence  # noqa: E402
from council.schema import (  # noqa: E402
    Field,
    Spec,
    ValidationError,
    describe,
    extract_json,
    repair_truncated,
    validate,
)
from retrieval.corpus import Corpus, Doc  # noqa: E402


def make_corpus() -> Corpus:
    return Corpus([
        Doc(node_id="1006.14(b)(1)", part="1006", section="1006.14",
            citation="12 CFR § 1006.14(b)(1)", heading="In general",
            body="A debt collector must not place telephone calls repeatedly.",
            node_type="rule", text="repeated telephone calls", interprets=None),
        Doc(node_id="1006.6(b)(1)", part="1006", section="1006.6",
            citation="12 CFR § 1006.6(b)(1)", heading="Unusual time",
            body="A debt collector must not communicate at an unusual time.",
            node_type="rule", text="unusual time or place", interprets=None),
    ])


CANDIDATES = [
    ("1006.14(b)(1)", "repeated telephone calls"),
    ("1006.6(b)(1)", "unusual time or place"),
]


# ------------------------------------------------------------------- schema


def test_extract_json_from_fenced_block():
    assert extract_json('here you go\n```json\n{"a": 1}\n```')["a"] == 1


def test_extract_json_ignores_preamble_prose():
    assert extract_json('Sure! {"a": 2} hope that helps')["a"] == 2


def test_singleton_is_coerced_to_a_list():
    """Asked for a list of one thing, small models return the thing."""
    spec = Spec("s", [Field("xs", "list")])
    assert validate('{"xs": "only-one"}', spec)["xs"] == ["only-one"]


def test_numbers_are_clamped_to_their_range():
    spec = Spec("s", [Field("n", "num", low=1, high=5)])
    assert validate('{"n": 99}', spec)["n"] == 5
    assert validate('{"n": -3}', spec)["n"] == 1


def test_missing_required_field_is_an_error_not_a_default():
    spec = Spec("s", [Field("needed", "str")])
    with pytest.raises(ValidationError):
        validate('{"other": "x"}', spec)


def test_malformed_list_element_is_dropped_not_the_whole_list():
    spec = Spec("s", [Field("xs", "list", item_fields=[Field("a", "str")])])
    out = validate('{"xs": [{"a": "keep"}, {"b": "drop"}, {"a": "keep2"}]}', spec)
    assert [x["a"] for x in out["xs"]] == ["keep", "keep2"]


def test_describe_renders_a_json_skeleton():
    spec = Spec("s", [Field("a", "str"), Field("b", "num", low=0, high=1)])
    rendered = describe(spec)
    assert '"a": "<text>"' in rendered and '"b": 0' in rendered


def test_echoed_placeholder_is_treated_as_absent():
    """REGRESSION: the model copied the prompt's skeleton back and `...` rendered
    into a brief as if it were a finding ("exposure: ..."). An optional field
    falls back to its default; a required one fails so the retry fires."""
    spec = Spec("s", [Field("needed", "str"),
                      Field("optional", "str", required=False, default="")])
    assert validate('{"needed": "real", "optional": "..."}', spec)["optional"] == ""
    assert validate('{"needed": "real", "optional": "<text>"}', spec)["optional"] == ""
    assert validate('{"needed": "real", "optional": "N/A"}', spec)["optional"] == ""
    with pytest.raises(ValidationError):
        validate('{"needed": "...", "optional": "x"}', spec)


def test_genuine_short_answers_are_not_mistaken_for_placeholders():
    spec = Spec("s", [Field("a", "str")])
    for real in ("No", "None found in the record", "$40.00", "2024"):
        assert validate(json.dumps({"a": real}), spec)["a"] == real


# --------------------------------------------------- truncation repair


def test_repair_recovers_complete_elements_from_a_cut_off_response():
    """REGRESSION: the dissent agent hit its token limit mid-string and the
    whole 30-second call was discarded. Complete elements are salvageable."""
    truncated = ('{"objections": [{"objection": "first", "strength": 0.4}, '
                 '{"objection": "second one that got cut off mid-sen')
    repaired = repair_truncated(truncated)
    assert repaired is not None
    assert len(repaired["objections"]) == 1
    assert repaired["objections"][0]["objection"] == "first"


def test_repair_returns_none_for_unsalvageable_text():
    assert repair_truncated("not json at all") is None


def test_repair_is_reached_through_extract_json():
    truncated = '{"a": 1, "b": "unterminated'
    assert extract_json(truncated)["a"] == 1


# ------------------------------------------------------------ citation gate


class Stub:
    def __init__(self, ok: bool, data: dict) -> None:
        self.ok, self.data, self.name = ok, data, "mapper"


def test_valid_candidate_index_resolves_to_a_corpus_row():
    ledger = Ledger()
    result = Stub(True, {"claims": [{"claim": "c", "candidate": 1, "confidence": 0.9}]})
    resolved = agents.resolve_claims(result, CANDIDATES, make_corpus(), ledger)
    assert len(resolved) == 1
    assert resolved[0]["node_id"] == "1006.14(b)(1)"
    assert ledger.accepted_citations == 1 and ledger.rejected_citations == 0


def test_out_of_range_candidate_is_rejected():
    """A model that indexes past the candidate list has invented a provision."""
    ledger = Ledger()
    result = Stub(True, {"claims": [{"claim": "c", "candidate": 99}]})
    assert agents.resolve_claims(result, CANDIDATES, make_corpus(), ledger) == []
    assert ledger.rejected_citations == 1


def test_invented_citation_string_cannot_resolve():
    """The Phase 4 exit criterion: a provision that does not exist has no row to
    join to, so it can never reach the page."""
    ledger = Ledger()
    result = Stub(True, {"claims": [
        {"claim": "made up", "citation": "12 CFR § 9999.99(z)"},
    ]})
    assert agents.resolve_claims(result, CANDIDATES, make_corpus(), ledger) == []
    assert ledger.rejected_citations == 1


def test_real_citation_string_resolves_even_without_an_index():
    ledger = Ledger()
    result = Stub(True, {"claims": [
        {"claim": "real", "citation": "12 CFR § 1006.6(b)(1)"},
    ]})
    resolved = agents.resolve_claims(result, CANDIDATES, make_corpus(), ledger)
    assert resolved[0]["node_id"] == "1006.6(b)(1)"


def test_failed_mapper_yields_no_claims():
    ledger = Ledger()
    assert agents.resolve_claims(Stub(False, {}), CANDIDATES, make_corpus(), ledger) == []


# ------------------------------------------------------------- degradation


def test_confidence_falls_for_each_unavailable_input():
    assert _adjust_confidence(0.9, [], []) > _adjust_confidence(0.9, ["harm"], [])
    assert _adjust_confidence(0.9, ["harm"], []) > _adjust_confidence(0.9, ["harm", "dissent"], [])


def test_confidence_falls_with_a_strong_objection():
    weak = _adjust_confidence(0.9, [], [{"strength": 0.1}])
    strong = _adjust_confidence(0.9, [], [{"strength": 0.9}])
    assert strong < weak


def test_confidence_stays_inside_bounds():
    assert 0.05 <= _adjust_confidence(0.9, ["a"] * 20, [{"strength": 1.0}]) <= 0.95
    assert _adjust_confidence(1.5, [], []) <= 0.95


def test_broken_agent_renders_as_unavailable_and_invents_nothing():
    """The Phase 4 exit criterion: a dead agent leaves a marked hole. The
    predecessor project answered a dead LLM call with a hardcoded paragraph
    asserting facts about a specific case; this must never do that."""
    run = CouncilRun(
        complaint_id="X1", narrative="n", company="Bank",
        facts={}, claims=[], harm={},
        unavailable=["harm assessor", "dissent"],
        synthesis={"disposition": "request more information",
                   "rationale": "insufficient input", "confidence": 0.3},
        ledger=Ledger(model="test"),
    )
    text = brief.render(run)
    assert "Harm assessment unavailable" in text
    assert "Dissent unavailable" in text
    assert "no substitute generated" in text
    assert run.degraded


def test_brief_never_prints_an_unresolved_claim():
    run = CouncilRun(
        complaint_id="X2", narrative="n", company=None,
        claims=[], unavailable=[], synthesis={},
        ledger=Ledger(model="test"),
    )
    text = brief.render(run)
    assert "No provision could be tied" in text
    assert "12 CFR" not in text


def test_brief_shows_dissent_above_the_disposition_is_not_required_but_present():
    run = CouncilRun(
        complaint_id="X3", narrative="n", company=None,
        claims=[], objections=[{"objection": "conduct was lawful", "strength": 0.8}],
        synthesis={"disposition": "close with explanation", "rationale": "r",
                   "confidence": 0.4},
        ledger=Ledger(model="test"),
    )
    text = brief.render(run)
    assert "conduct was lawful" in text
    assert "DISSENT" in text


# ------------------------------------------------------------------ ledger


def test_ledger_tracks_failures_and_totals():
    ledger = Ledger(model="m")
    ledger.record(Entry(agent="a", status="ok", tokens_in=100, tokens_out=50, latency_ms=10))
    ledger.record(Entry(agent="b", status="failed", error="boom", latency_ms=5))
    assert ledger.failed == ["b"]
    assert ledger.tokens_in == 100 and ledger.tokens_out == 50
    assert ledger.summary()["latency_ms"] == 15.0


def test_citation_acceptance_defaults_to_one_when_nothing_was_cited():
    assert Ledger().citation_acceptance == 1.0


# ---------------------------------------------------------------- synthesis


def test_disposition_is_snapped_onto_the_allowed_set():
    class Echo:
        model = "echo"
        def generate(self, prompt, max_tokens=0):
            return ('{"predicted_outcome": "explanation", "relief_likelihood": 0.2, '
                    '"disposition": "Refer To Regulator immediately", '
                    '"rationale": "r", "confidence": 0.7}')

    result = agents.synthesise(Echo(), Ledger(), "n", {}, [], {}, [], {}, [])
    assert result.data["disposition"] == "refer to regulator"


def test_unrecognisable_disposition_falls_back_conservatively():
    class Echo:
        model = "echo"
        def generate(self, prompt, max_tokens=0):
            return ('{"predicted_outcome": "relief", "relief_likelihood": 0.8, '
                    '"disposition": "escalate to mars", "rationale": "r", '
                    '"confidence": 0.9}')

    result = agents.synthesise(Echo(), Ledger(), "n", {}, [], {}, [], {}, [])
    assert result.data["disposition"] == "request more information"
    assert result.data["disposition_coerced"] is True


# ------------------------------------------------------------------- outcome


def test_company_response_maps_to_the_binary_target():
    from council.outcome import EXPLANATION, RELIEF, to_binary

    assert to_binary("Closed with monetary relief") == RELIEF
    assert to_binary("Closed with non-monetary relief") == RELIEF
    assert to_binary("Closed with explanation") == EXPLANATION
    # "Untimely response" says the company missed the clock, not what it did.
    assert to_binary("Untimely response") is None
    assert to_binary(None) is None


def test_scoring_exposes_a_useless_majority_predictor():
    """The point of macro-F1 here: at a ~21% base rate, always predicting the
    majority scores 79% accuracy while finding nothing."""
    from council.outcome import EXPLANATION, RELIEF, score

    truth = [RELIEF] * 21 + [EXPLANATION] * 79
    predicted = [EXPLANATION] * 100
    s = score("majority", truth, predicted)
    assert s.accuracy == pytest.approx(0.79)
    assert s.relief_recall == 0.0
    assert s.relief_f1 == 0.0
    assert s.macro_f1 < 0.5


def test_perfect_prediction_scores_one():
    from council.outcome import EXPLANATION, RELIEF, score

    truth = [RELIEF, EXPLANATION, RELIEF]
    s = score("perfect", truth, list(truth))
    assert s.accuracy == 1.0 and s.macro_f1 == pytest.approx(1.0)


def test_synthesiser_emits_forecast_and_recommendation_separately():
    """Forecasting what the institution will do and recommending what the
    analyst should do are different questions; only the first is scoreable."""
    class Echo:
        model = "echo"
        def generate(self, prompt, max_tokens=0):
            return ('{"predicted_outcome": "RELIEF likely", "relief_likelihood": 0.7,'
                    '"disposition": "route to institution", "rationale": "r",'
                    '"confidence": 0.6}')

    result = agents.synthesise(Echo(), Ledger(), "n", {}, [], {}, [], {}, [])
    assert result.data["predicted_outcome"] == "relief"
    assert result.data["disposition"] == "route to institution"
