# Redress

Consumer-finance complaint triage grounded in federal regulation. Free-text
grievances are mapped to the provisions of 12 CFR they implicate, and every
claim the system makes is bound to a real regulation row before it can be shown.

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
python -m pytest tests ingest/tests -q       # 103 tests
```

Everything runs locally at zero API cost. Both data sources are US Government
works in the public domain and need no credentials.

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

The mapper agent never writes a citation string. It selects from numbered
provisions that retrieval actually returned, and the renderer resolves those
selections against corpus rows. A provision the model invents has no row to join
to, so it cannot reach the page.

Over 8 real complaints the gate **rejected 27.8% of attempted citations** —
roughly one in four provisions this model wanted to cite was not supportable,
and none of them reached the analyst.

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

## Architecture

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

eval.py · eval_outcome.py · run_council.py · precompute.py
reports/      every number in this README, dated, with its raw JSON
```

**Why the parser is the hard part.** Regulations are a tree and the path through
it *is* the citation, but eCFR ships them as flat `<P>` siblings with the
structure encoded only in leading `(a)`/`(1)`/`(i)`/`(A)` markers. Three things
make that non-trivial, each found by a wrong number rather than by reading code:

- **The hierarchy cycles** — `(a)→(1)→(i)→(A)→(1)→(i)`. Pinning each marker kind
  to one depth collapses § 1026.36(f)(3)(ii)(A)(1)(i) onto level 3, where it
  collides with an existing paragraph and strands everything after it.
- **`(i)` after `(h)` is ambiguous** — ninth letter, or first romanette? Both are
  legal CFR and left context cannot decide. It needs one marker of lookahead:
  `(ii)` proves romanette, `(j)` proves paragraph.
- **Not every parenthesis is structure** — `(iii) Placed to the persons described
  in § 1006.6(d)(1)(ii) through (vi)` contains one structural marker and four
  citations.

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
| 1 | Skeleton, auth, RLS schema, deploy | not started |
| 2 | Corpus ingestion | **done** — 11,255 nodes, 0 unplaced markers |
| 3 | Retrieval + ablation | **done** — R@1 50.2% → 80.8% |
| 4 | Agent council and briefs | **done** — 100% citation existence, 27.8% rejected |
| 5 | Consumer and supervisor surfaces | not started |
| 6 | Hardening and write-up | **this document** |

103 tests. Each regression case is a bug that actually occurred, and most were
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
