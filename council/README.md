# Council

Phase 4. Six agents produce an analyst brief from a complaint narrative: five
LLM agents and one deterministic.

```bash
python run_council.py --limit 1                      # one brief, full text
python run_council.py --limit 8 --quiet              # batch, metrics only
python run_council.py --complaint 9914858
python run_council.py --limit 2 --break-agent harm,dissent   # degradation check
```

| Agent | Kind | Output |
|---|---|---|
| Extractor | LLM | institution, dates, amounts, completeness, missing facts |
| Regulation Mapper | LLM | claims bound to candidate provisions |
| Harm Assessor | LLM | severity, urgency, exposure, justification |
| Pattern Analyst | **deterministic** | neighbours, institution volume, untimely rate vs sector |
| Dissent | LLM | objections with strengths, strongest reason to close |
| Synthesiser | LLM | disposition, rationale, confidence, what would change it |

Extractor, mapper, harm and pattern are independent. Dissent runs after them
because it needs something to argue with. The synthesiser runs last and is told
which inputs are missing.

## The citation gate

The mapper never writes a citation string. It receives the provisions retrieval
returned, numbered, and selects among them; the renderer resolves those
selections against corpus rows. A provision the model invents has no row to join
to, so it cannot reach the page. Hallucination becomes a lookup failure.

Free-text citations are still parsed when a model volunteers one, purely so the
rejection rate is measured rather than assumed.

Over 8 real complaints the gate **rejected 5 of 18 citations — 27.8%**. Every
citation that did render resolves to a real corpus row. That number is the
argument for the design: roughly one in four citations this model wanted to make
was not supportable, and none of them reached the analyst.

## Degradation

Any agent may fail. When one does, its section renders as

```
[Harm assessment unavailable — agent failed; no substitute generated]
```

the synthesiser is told the input is missing, and confidence is penalised in
code rather than left to the model — a model told an input is missing still
tends to report the confidence it would have had anyway.

```python
confidence -= 0.15 * len(unavailable)
confidence -= 0.25 * max(objection strengths)
```

This is the specific failure the predecessor project shipped, where a dead LLM
call fell back to a hardcoded paragraph asserting facts about a particular case.
Two tests pin it: a broken agent must render as unavailable, and an unresolved
claim must never print.

## Results — 8 complaints, test split, qwen2.5:3b

```
wall clock            636s   (79s per case)
citations accepted    13
citations rejected     5     by the resolution gate  (27.8%)
citation existence    100%   every rendered citation resolves to a corpus row
runs with dissent      8/8
degraded runs          0/8
```

Confidence spreads sensibly and tracks the evidence:

| complaint | product | conf | claims | objections | max strength |
|---|---|---:|---:|---:|---:|
| 9914858 | Money transfer | 0.78 | 6 | 1 | 0.10 |
| 9998872 | Credit reporting | 0.75 | 1 | 1 | 0.20 |
| 9999717 | Credit reporting | 0.73 | 3 | 3 | 0.30 |
| 7453197 | Credit reporting | 0.73 | 1 | 4 | 0.30 |
| 9991155 | Debt collection | 0.65 | 1 | 4 | 0.60 |
| 9849824 | Payday loan | 0.53 | 0 | 3 | 0.30 |
| 9833226 | Debt or credit mgmt | 0.42 | 0 | 3 | 0.30 |
| 9976495 | Mortgage | 0.40 | 1 | 4 | 0.40 |

### Dissent is load-bearing, not decoration

The design doc's test for the dissent agent is whether removing it changes
anything. Re-running synthesis on the same cases with the objections withheld:

| complaint | with dissent | without | changed |
|---|---|---|---|
| 9914858 | refer to regulator (0.80) | request more information (0.50) | yes |
| 9998872 | refer to regulator (0.80) | request more information (0.50) | yes |
| 9976495 | refer to regulator (0.50) | request more information (0.50) | yes |
| 7453197 | request more information (0.40) | request more information (0.50) | yes |

**4/4.** Note the direction is not always downward: specific objections give the
synthesiser more to reason from, so it commits harder in three of four cases,
and the code-side penalty then pulls the final number back. Dissent is changing
the decision, which is the bar.

## Outcome forecast — the retarget, and what it showed

The disposition problem below was fixed by pointing the synthesiser at a label
that exists. CFPB records `company_response` on every complaint; collapsed to
**relief** (monetary or non-monetary) against **explanation**, that is a real
target with a 20.7% base rate.

The synthesiser now emits two fields that are deliberately not the same thing:

- `predicted_outcome` — a forecast of what the institution will do. Scored.
- `disposition` — a recommendation for the analyst. Normative, so not scored.

Conflating a forecast with a recommendation would make the metric look like it
validated the advice. It does not.

### Baselines, full test split (n=483)

| predictor | acc | macro-F1 | relief P | relief R | relief F1 |
|---|---:|---:|---:|---:|---:|
| majority class | 79.3% | 0.442 | 0.000 | 0.000 | 0.000 |
| **product prior** | **79.7%** | **0.647** | 0.515 | 0.350 | 0.417 |
| kNN over narratives | 77.2% | 0.628 | 0.439 | 0.360 | 0.396 |

Accuracy is a trap at this base rate: majority class scores 79.3% while finding
zero relief cases. Macro-F1 and relief recall are the only numbers that mean
anything, and a test that pins this is in the suite so nobody later reports
accuracy alone.

Note that a one-line dictionary lookup on the product label beats embedding kNN
over the narrative text. Relief rates run from 2.8% (student loan) to 50.9%
(credit reporting), and that single feature carries more outcome signal than
what the consumer actually wrote.

### The council against the same subset (n=40)

| predictor | acc | macro-F1 | relief P | relief R | relief F1 |
|---|---:|---:|---:|---:|---:|
| majority class | 80.0% | 0.444 | 0.000 | 0.000 | 0.000 |
| **product prior** | 75.0% | **0.609** | 0.375 | 0.375 | 0.375 |
| kNN over narratives | 72.5% | 0.549 | 0.286 | 0.250 | 0.267 |
| council (6 agents, LLM) | 75.0% | 0.567 | 0.333 | 0.250 | 0.286 |

Exact McNemar on the paired outcomes:

| comparison | wins / losses | p | |
|---|---:|---:|---|
| council vs product prior | 3 / 3 | 1.000 | not significant |
| council vs majority | 2 / 4 | 0.688 | not significant |

**An 80-second, six-agent council is statistically indistinguishable from a
free dictionary lookup.** Three wins, three losses, p=1.000 — a literal tie. It
does clear majority class on macro-F1 (0.567 vs 0.444) by predicting relief at
all, but that gap is not significant on accuracy either.

n=40 is underpowered and the report says so: separating a macro-F1 gap of ~0.04
would need several hundred cases, which at 88 seconds each is roughly twelve
hours of local inference. The honest claim is "no detectable advantage", not
"no advantage".

### What this means for the architecture

The result is consistent with Phase 3, where the LLM expansion and rerank stages
also failed to beat cheap methods. Taken together the two phases point the same
way: **with a 3B local model, the LLM should not be doing the scoring.**

That is not an argument against the council, it is an argument about which job
it has. The product prior cannot produce a cited provision, an objection, or an
audit trail; it emits a number. The council produces the brief — claims bound to
real CFR rows, a dissent that changes the decision 4/4 times, and a marked hole
when an agent dies. The sensible architecture is to let the cheap predictor rank
the queue and let the council explain the cases the ranking surfaces.

Whether a frontier model would close the gap is untested here and would be the
first thing to check on hosted inference. The harness now makes that a one-line
experiment.

## Historical: the disposition taxonomy did not fit this corpus

All 8 runs returned **refer to regulator**. A triage system that always says the
same thing performs no triage, so this is a real defect and not a rounding
error.

It is not a model failure. Probing the synthesiser directly with three
constructed complaints:

| complaint | disposition |
|---|---|
| "I did not like the agent's tone, nothing was wrong with my account" | close with explanation |
| "Something happened with my account last month, please look into it" | request more information |
| "Collector called 14 times in 3 days including 6am and my workplace" | refer to regulator |

The synthesiser discriminates correctly. The problem is that **every complaint in
this corpus was already filed with the CFPB**, so "refer to regulator" is close
to tautological for the whole dataset. The taxonomy was written for an intake
queue; the data is a regulator's post-intake queue.

The fix is available in the data and mirrors what made Phase 3 measurable. CFPB
records `company_response` for every complaint — *Closed with explanation*,
*Closed with monetary relief*, *Closed with non-monetary relief*, *Untimely
response*. That is a real outcome label on 3.8 M rows. Retargeting the
synthesiser to predict it would replace an invented taxonomy with a grounded one
and, more importantly, give the council the thing it currently lacks: a metric.
Right now the brief's factual scaffolding is measured (citations, degradation,
dissent yield) while its central judgement is not.

## Notes

**Truncation repair.** The dissent agent failed on the first live run: the token
limit cut its JSON mid-string because the model echoed a long provision
verbatim. Rather than only raise the limit, `schema.repair_truncated` walks back
to the last cleanly-closable point and salvages the complete elements — a
thirty-second call should not be discarded because the final bracket is missing.

**Pattern analysis is deterministic on purpose.** "This institution has 65
complaints and answers 0% of them late, against a 2% sector rate" is computed
from the corpus, not recalled by a model. Only the train split is searched, so a
test complaint cannot find itself among its own neighbours.

**Disposition snapping.** The synthesiser's free-text disposition is snapped onto
the allowed set by substring then by word overlap. Anything unrecognisable falls
back to *request more information* — the conservative option — and the coercion
is flagged in the output rather than hidden.
