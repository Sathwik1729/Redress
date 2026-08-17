# Redress

Consumer-finance complaint triage grounded in federal regulation. Free-text
grievances are mapped to the provisions of 12 CFR they implicate, and every
claim the system makes is bound to a real regulation row before it can be shown.

The problem, concretely. Someone writes:

> *"they kept calling me at work after I told them to stop"*

Somewhere in 12 CFR § 1006.6(b)(1)(iii) the government says a debt collector
must not communicate *"at the consumer's place of employment if the debt
collector knows or has reason to know that the consumer's employer prohibits
such communications."* Same event, two professions, almost no shared vocabulary.
Redress closes that gap — and, more to the point, proves it closed it.

The point of the project is that **the retrieval is measured, not asserted.**
Ground truth comes free: the CFPB labels every complaint with a `product` at
intake, and which CFR part governs a product is a matter of statute. That yields
a benchmark of thousands of queries with no hand annotation — and it is what
caught three plausible-sounding components being measurably useless before they
shipped.

```bash
pip install -r requirements.txt
ollama pull nomic-embed-text && ollama pull qwen2.5:3b

python ingest/fetch.py                       # six CFR parts, version-pinned
for p in 1002 1005 1006 1022 1024 1026; do
  python ingest/build.py ingest/data/title-12-part-$p.xml --out ingest/out
done
python ingest/complaints.py --per-product 300
python precompute.py                         # embed corpus + queries (~35 min, CPU)

python eval.py --split test                  # the retrieval ablation
python eval_outcome.py                       # outcome forecast vs baselines
python run_council.py --limit 1              # one analyst brief
python -m pytest tests ingest/tests -q       # 134 tests
```

Or `./reproduce.sh` to run all of it end to end, `./reproduce.sh fast` to skip
the embedding step. A rendered brief is committed at
[`examples/sample-brief.txt`](examples/sample-brief.txt) if you would rather read
the output than generate it.

Everything runs locally at zero API cost. Both data sources are US Government
works in the public domain and need no credentials. `pytest` passes on a bare
clone — the retrieval and council suites build synthetic corpora, and the
end-to-end ingest tests skip themselves until the CFR XML is fetched.

---

## Headline results

### Retrieval — 448 held-out queries

| Configuration | R@1 | R@3 | R@10 | nDCG@10 | MRR | P@10 | p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 50.2% | 72.5% | 90.2% | 0.698 | 0.633 | 0.519 | 0.8 ms |
| Vector only | 53.6% | 72.8% | 85.7% | 0.694 | 0.642 | 0.544 | 1.2 ms |
| RRF hybrid | 52.9% | 73.2% | 89.3% | 0.712 | 0.650 | 0.546 | 2.1 ms |
| **RRF + part filter** | **80.8%** | **85.5%** | 89.5% | **0.849** | **0.836** | **0.805** | 2.6 ms |

**+30.6 points of recall@1 over the lexical baseline, for 1.8 ms.** Exact
McNemar against RRF: 137 wins, 12 losses, p = 4.9e-28.

R@1 is the headline because part-level ground truth makes R@10 saturate — with
six parts, touching the right regulation somewhere in ten results is easy.

### Corpus — 12 CFR Chapter X, version 2026-08-01

| Part | Reg | Rules | Comments | Bound to a rule | Xrefs resolved |
|---|---|---:|---:|---:|---:|
| 1002 | B — Equal Credit Opportunity | 491 | 441 | 100% | 96.8% |
| 1005 | E — Electronic Fund Transfers | 861 | 632 | 100% | 99.4% |
| 1006 | F — Debt Collection | 343 | 137 | 100% | 100% |
| 1022 | V — Fair Credit Reporting | 856 | — | *no Supplement I* | 96.6% |
| 1024 | X — RESPA | 750 | 192 | 100% | 99.2% |
| 1026 | Z — Truth in Lending | 3,608 | 2,944 | 99.8% | 98.8% |
| | **total** | **6,909** | **4,346** | | |

**11,255 citable nodes, zero unplaced markers.**

### Council — 8 complaints end to end

```
citations accepted     13
citations rejected      5      27.8%, by the resolution gate
citation existence    100%     every rendered citation resolves to a corpus row
runs with dissent     8/8      and dissent changed the decision 4/4 when ablated
degraded runs         0/8      broken-agent check passes: marked, never fabricated
```

---

## Three findings

### 1. Rank fusion can score below both of its inputs

RRF scored **0.0% R@1 on credit reporting**, the largest real-world complaint
category, against 22.0% for BM25 and 14.6% for dense retrieval alone.

```
first Reg V node:  bm25 median rank 3 (35/41)   vector 8.5 (32/41)   rrf 5 (35/41)
Jaccard overlap of the Reg V nodes each retriever surfaces:  0.08
```

Both retrievers agree Reg V is relevant; they almost never agree on *which
paragraph*. RRF accumulates mass per document, so a diffuse signal never
concentrates on any single node — while Reg Z, at 59% of the index, wins on
consistent agreement. No fusion constant fixes this. Knowing which regulation
the complaint is about does, which is the part filter above.

The aggregate had moved +2.7 points and looked healthy while one category sat at
zero. That is the argument for reporting per-segment numbers at all.

### 2. Hallucinated citations are a foreign-key problem

Over 8 real complaints the citation gate **rejected 27.8% of attempted
citations**, with 100% of those that rendered resolving to a real corpus row.
Roughly one in four provisions the model wanted to cite was not supportable, and
none of them reached the analyst.

The gate is not a filter applied after the fact — agents emit references to rows
rather than prose, so an invented provision has nothing to join to and cannot be
rendered at all. Mechanism in [How it works §4](#4-the-citation-gate).

### 3. Three LLM components measured worse than free alternatives

| component | result | p |
|---|---|---:|
| Query expansion | −3.3 R@1, no measurable effect | 0.754 |
| Listwise reranking | −18.3 R@1 vs BM25, at 40,000× the latency | 0.043 |
| Outcome forecasting | tied 3–3 with a one-line dictionary lookup | 1.000 |

All three sounded reasonable. None survived measurement. This is the return on
building the evaluation harness before the features, and it is the part of the
project worth talking about.

It measures `qwen2.5:3b`, not the techniques — a 3B model is a weak reranker and
a frontier model could plausibly reverse it. What is established is that these
configurations should not ship, and that LLM stages cannot be assumed to help.

The corollary shapes the architecture: let the cheap predictor rank the queue,
and let the council do what the baseline cannot — produce a cited, auditable
brief with a dissent attached.

---

## How it works

```
complaint narrative
   ↓
[1] part classifier   →  which regulation governs this?      kNN        ~1 ms
   ↓
[2] retrieval         →  which paragraphs, specifically?     BM25+vec   ~2 ms
   ↓
[3] council           →  what does it mean, and what now?    6 agents   ~80 s
   ↓
[4] citation gate     →  can every claim be proven?          DB join
   ↓
analyst brief
```

```
ingest/       eCFR XML  ->  citable nodes
  ecfr/       markers · segmentation · parsing · xrefs · official interpretations
  fetch.py    download CFR parts, version-pinned for reproducibility
  build.py    parse a part, write JSONL, print the ingest report
  complaints.py   stratified CFPB sample, deterministic hash splits

retrieval/    BM25 · dense vectors · RRF fusion · part filter · LLM expansion/rerank
  goldset.py  CFPB product label -> governing CFR part
  classify.py kNN part classifier (the +27.9 point stage)
  metrics.py  recall@{1,3,10} · nDCG · MRR

council/      six agents -> analyst brief
  agents.py   extractor · mapper · harm · dissent · synthesis + the citation gate
  pattern.py  deterministic — computed from the corpus, no model call
  brief.py    renderer: unresolved claims and dead agents cannot be hidden
  outcome.py  forecast target + baselines

api/          FastAPI service: auth, tenancy, the HTTP surface
  db.py       tenant-scoped sessions; the privileged path, allowlisted
  auth.py     Argon2, bearer sessions, require_role at the route boundary
  migrate.py  apply migrations, seed roles, load the corpus
migrations/   schema with RLS enabled in the file that creates each table

eval.py · eval_outcome.py · run_council.py · precompute.py · reproduce.sh
reports/      every number in this README, dated, with its raw JSON
examples/     a rendered analyst brief, committed so output is readable on sight
.github/      CI: unit tests, plus the real parser run against live eCFR
```

**CI enforces the ingest invariants.** Part 1006 is 231 KB and needs no
embeddings, so every push re-parses the live document and fails the build on any
unplaced marker, unbound commentary anchor, missing known provision, or
cross-reference resolution below 99%. A citation that points at the wrong
provision looks perfectly well-formed, so parsing the real document is the only
check that catches a regression.

### 1. Ingestion — making regulations citable

The hard part is not volume. It is that **the citation *is* the structure**, and
eCFR does not ship the structure. Every `<P>` is a flat sibling, and the tree
exists only inside the leading markers:

```xml
<P>(b) Repeated or continuous telephone calls—(1) In general. …</P>
<P>(2) Telephone call frequencies. (i) Subject to the exclusions in paragraph (b)(3)…</P>
<P>(A) More than seven times within seven consecutive days; nor</P>
```

Producing `12 CFR § 1006.14(b)(2)(i)(A)` means reconstructing that path from the
markers alone. Three things make it genuinely hard, and each one silently
produced wrong citations before a report caught it:

- **The hierarchy cycles** — `(a)→(1)→(i)→(A)→(1)→(i)`. Pinning each marker kind
  to one depth collapses § 1026.36(f)(3)(ii)(A)(1)(i) onto level 3, where it
  collides with an existing paragraph and strands everything after it.
- **`(i)` after `(h)` is ambiguous** — ninth letter, or first romanette? Both are
  legal CFR and left context cannot decide. The parser applies each reading to a
  trial stack and asks which one explains the *next* marker: `(ii)` proves
  romanette, `(j)` proves paragraph. One marker of lookahead, and it is required
  for correctness rather than an optimisation.
- **Not every parenthesis is structure** — `(iii) Placed to the persons described
  in § 1006.6(d)(1)(ii) through (vi)` contains one structural marker and four
  citations. A marker only counts as structure where structure is possible:
  start of paragraph, after an em dash, or after a sentence break not preceded
  by a referring word.

Ingestion also links **Supplement I**, the CFPB's binding commentary, to the
rules it construes — comment `1006.14(b)(2)(i)-1` becomes a foreign key to node
`1006.14(b)(2)(i)`. That edge matters more than it sounds:

> **The rule** says a collector is *presumed to comply … if the debt collector
> places a telephone call to a particular person neither:*
> **The commentary** says *more than seven times within seven consecutive days.*

The rule states the requirement abstractly; the commentary carries the number
the consumer is actually asking about. Retrieval needs both, labelled.

Each node is embedded with its ancestry prefixed, so an isolated clause stays
interpretable on its own:

```
12 CFR § 1006.14(b)(2)(i) — Subpart B—Rules for FDCPA Debt Collectors >
Harassing, oppressive, or abusive conduct > Repeated or continuous telephone calls
Subject to the exclusions in paragraph (b)(3) of this section…
```

### 2. Retrieval — four stages, each measured separately

**Part classifier.** kNN over 2,183 training narratives, which are already
embedded for retrieval, so it costs one matrix multiply and no new model.
Neighbours vote for *CFR parts* rather than products, since several products map
to one part. It selects the smallest set of parts reaching 65% of the vote mass
— tuned on dev, ~1.38 parts per query — and retrieval is restricted to those.

**BM25.** Okapi, k1=1.2 / b=0.75, 7,767-term inverted index. The tokenizer keeps
`1026.13` as a single token; splitting on the period would destroy the highest
signal term a citation query can contain.

**Dense vectors.** `nomic-embed-text`, 768 dimensions, cosine over a normalised
matrix. At 10 K nodes an exact matmul takes milliseconds, so there is nothing to
approximate; HNSW only becomes necessary once this moves to Postgres.

**Reciprocal rank fusion.** `score(d) = Σ 1/(60 + rank)`. Rank fusion rather
than a weighted score blend because BM25 scores are unbounded sums of IDF terms
while cosine is confined to [−1, 1] — a linear blend needs per-corpus tuning and
drifts whenever the term distribution shifts. RRF reads only positions.

The classifier is not an obvious stage; it exists because fusion alone failed in
a specific, diagnosable way. See [finding 1](#1-rank-fusion-can-score-below-both-of-its-inputs).

### 3. The council — six agents

| Agent | Kind | Produces |
|---|---|---|
| Extractor | LLM | institution, dates, amounts, completeness, what is still missing |
| Regulation Mapper | LLM | claims bound to specific provisions |
| Harm Assessor | LLM | severity, urgency, exposure, with the justifying span |
| **Pattern Analyst** | **deterministic** | nearest prior complaints, institution volume, untimely rate vs sector |
| Dissent | LLM | objections with strengths — argues *against* acting |
| Synthesiser | LLM | outcome forecast, recommendation, confidence |

Extractor, mapper, harm and pattern are independent. Dissent runs after them
because it needs something to argue with. The synthesiser runs last and is told
which inputs are missing.

**Pattern is deliberately not an LLM.** "This institution has 65 complaints and
answers 0% of them late, against a 2% sector rate" is computed from the corpus,
not recalled by a model. Train split only, so a test complaint cannot find
itself among its own neighbours.

**Dissent is not decoration.** A council whose members all read the same evidence
and all try to be helpful converges and reports high confidence. An agent whose
only instruction is to defeat the case costs one call, and measured by
withholding its objections and re-running synthesis, it **changed the decision
4 times out of 4**.

### 4. The citation gate

The architectural core, and the reason the briefs are trustworthy. **The mapper
never writes a citation string.** It receives the provisions retrieval returned,
numbered, and selects among them:

```
[1] A debt collector must not place telephone calls repeatedly…
[2] …at the consumer's place of employment…

→ {"claim": "…", "candidate": 2, "confidence": 0.8}
```

The renderer resolves `candidate: 2` to a node ID and joins it against the
corpus. A provision the model invents has no row to join to, so it cannot reach
the page. Hallucination becomes a lookup failure — countable, and counted.

Degradation follows the same principle. Any agent may fail; when one does its
section renders as `[Harm assessment unavailable — agent failed; no substitute
generated]`, the synthesiser is told, and confidence is penalised **in code**
(−0.15 per missing input, −0.25 × strongest objection) rather than left to the
model, which otherwise reports the confidence it would have had anyway.

### 5. The service — tenancy that the database enforces

```bash
createdb redress
export REDRESS_DATABASE_URL="dbname=redress"
python -m api.migrate --seed --load-corpus
uvicorn api.app:app --port 8000
```

Verified against a running server and a real database:

```
health (public)                 200
protected route, no token       401   <- Phase 1 exit criterion
login                           token issued
protected route, with token     200
analyst -> supervisor route     403   authenticated, not permitted
wrong password                  401
GET /regulations/1006.14(b)(2)(i)      12 CFR § 1006.14(b)(2)(i), 3 bound comments
GET /regulations/9999.99(z)     404
```

Three commitments, each written against a specific failure in the predecessor
project:

**RLS is enabled in the migration that creates each table**, and `FORCE`d so the
owner is not exempt. A table with no policy is unreadable, so an omission fails
at the first query rather than quietly exposing every tenant. The predecessor
had policies written and nothing enforcing them, because every query ran through
a service-role client that bypasses RLS.

**The privileged path is allowlisted and unreachable from HTTP.** `db.session()`
sets `app.user_id` and `app.org_id` per transaction so policies apply;
`db.privileged()` refuses to run unless the caller names itself among four
permitted reasons, and a test parses `api/app.py` to prove no route calls it.

**Authorization sits on the handler, not the page.** The predecessor guarded
`/hr-admin` pages with middleware while leaving `/api/hr-admin/*` open — every
protected page's data was one curl away. Here `require_role(...)` is a dependency
in the route signature, and the exit-criterion test is parameterised over every
protected route so a new one added without it fails.

The citation gate also becomes a database constraint: `claim_citation.reg_node_id`
is `NOT NULL REFERENCES reg_node(node_id)`, so a fabricated provision cannot be
stored even if the application-level gate were bypassed by a bug.

### 6. Evaluation — why any of this is believable

Annotating query→passage relevance is the usual blocker for evaluating a domain
RAG system. Here it is avoidable, because CFPB assigns every complaint a
`product` at intake and which CFR part governs a product is a matter of statute:

```
Debt collection    → 1006 (Reg F)        Credit card   → 1026 (Reg Z)
Credit reporting   → 1022 (Reg V)        Mortgage      → 1024 + 1026
Checking / prepaid → 1005 (Reg E)        Student loan  → 1026
```

Every comparison uses an **exact McNemar test on paired per-query outcomes**, not
a difference of averages, and the eval CLI prints what it excluded and why.

---

## Honest limitations

- **Ground truth is part-level, not passage-level.** The benchmark cannot tell a
  well-targeted paragraph from a badly-targeted one inside the right regulation.
  It is directionally valid for comparing configurations, which is what an
  ablation needs, but absolute numbers read higher than passage-level labels
  would give.
- **Labels reflect where the consumer filed, not what they wrote.** A complaint
  filed under *Debt collection* whose narrative is about credit-report errors is
  labelled 1006 while its content is 1022. That caps achievable R@1 for reasons
  unrelated to retrieval quality.
- **Mortgage is easier than it looks** — the only product with two acceptable
  parts, so it gets two chances and scores ~97% against a 63–98% field.
- **The council evaluation is n=40 and underpowered.** Separating a macro-F1 gap
  of ~0.04 needs several hundred cases, ≈12 hours of local inference. "No
  detectable advantage" is the claim, not "no advantage".
- **Not deployed.** Phase 1 (auth, RLS schema, hosting) was skipped in favour of
  building the measurable core first. There is no running application.
- Products with no confident CFR mapping are **excluded** from evaluation rather
  than assigned a plausible part — 37 test queries under "Debt or credit
  management". A wrong gold label silently penalises the retriever that is
  behaving correctly.

## Status

| Phase | | |
|---|---|---|
| 1 | Schema, auth, RLS, API | **done** — 401/403 enforced, tenant isolation tested against real Postgres |
| 2 | Corpus ingestion | **done** — 11,255 nodes, 0 unplaced markers |
| 3 | Retrieval + ablation | **done** — R@1 50.2% → 80.8% |
| 4 | Agent council and briefs | **done** — 100% citation existence, 27.8% rejected |
| 5 | Consumer and supervisor surfaces | not started |
| 6 | Hardening and write-up | **this document** |

Still open: Phase 5 (consumer and supervisor UI). The API is built and tested but has not been deployed to a public URL.

134 tests. Each regression case is a bug that actually occurred, and most were
silent corruptions — a citation pointing at the wrong provision while looking
entirely well-formed.

Component detail: [`ingest/README.md`](ingest/README.md) ·
[`retrieval/README.md`](retrieval/README.md) · [`council/README.md`](council/README.md)

## Data and disclaimer

- **eCFR versioner API** — full XML of 12 CFR Parts 1002, 1005, 1006, 1022,
  1024, 1026, pinned to a version date so a corpus build is reproducible and a
  citation stored in a brief still means what it meant when written.
- **CFPB Consumer Complaint Database** — 3.8 M complaints with consumer
  narratives, each labelled `product`, `sub_product`, `issue`, `sub_issue` at
  intake, with `company_response` recording the outcome.

Both are US Government works in the public domain. Redress is an unaffiliated
technical project, not a regulatory service, and produces decision support
rather than legal advice.
