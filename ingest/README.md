# eCFR ingestion

Turns CFR parts into citable, retrieval-ready nodes. Phase 2 of Redress.

Regulations are not prose, they are a tree, and the path through that tree *is*
the citation. eCFR ships them as a flat list of `<P>` siblings with the tree
encoded only in leading `(a)`/`(1)`/`(i)`/`(A)` markers, so the whole job is
reconstructing that structure without corrupting it. A citation that is subtly
wrong looks perfectly well-formed and fails silently at query time, which is why
every run prints a report instead of exiting quietly.

No third-party dependencies for the parser itself — `xml.etree` and `re`.
`pytest` for the tests.

## Usage

```bash
python fetch.py                              # all six parts, version-pinned
python fetch.py 1006 --date 2026-08-01       # one part, specific version
python build.py data/title-12-part-1006.xml --out out
python -m pytest tests/ -q
```

`fetch.py` pins a version date rather than defaulting to today, so a corpus
build is reproducible and a citation stored in a brief still means what it meant
when it was written.

## Output

`build.py` writes two JSONL files per part:

- `part-NNNN-nodes.jsonl` — one row per provision and per official
  interpretation, carrying `node_id`, `citation`, `path`, `heading`, `body`,
  `node_type`, `interprets`, and `embed_text`
- `part-NNNN-xrefs.jsonl` — the cross-reference graph, each edge flagged
  resolved or not

`embed_text` is the field to vectorise. It prefixes the node's ancestry so an
isolated clause stays interpretable on its own:

```
12 CFR § 1006.14(b)(2)(i) — Subpart B—Rules for FDCPA Debt Collectors >
Harassing, oppressive, or abusive conduct > Repeated or continuous telephone
calls or telephone conversations
Subject to the exclusions in paragraph (b)(3) of this section, a debt collector
is presumed to comply with paragraph (b)(1) of this section and FDCPA section
806(5) ...
```

## Current results

Version 2026-08-01, all six CFPB-administered parts of 12 CFR Chapter X.

| Part | Reg | Rules | Comments | Bound | Xrefs resolved | Unparsed anchors |
|-----:|-----|------:|---------:|------:|---------------:|-----------------:|
| 1002 | B — Equal Credit Opportunity | 491 | 441 | 100% | 96.8% | 1 |
| 1005 | E — Electronic Fund Transfers | 861 | 632 | 100% | 99.4% | 0 |
| 1006 | F — Debt Collection | 343 | 137 | 100% | 100% | 0 |
| 1022 | V — Fair Credit Reporting | 856 | — | no Supplement I | 96.6% | 0 |
| 1024 | X — RESPA | 750 | 192 | 100% | 99.2% | 0 |
| 1026 | Z — Truth in Lending | 3,608 | 2,944 | 99.8% | 98.8% | 7 |
| | **total** | **6,909** | **4,346** | | | |

Zero unplaced markers across all six parts.

**Known gaps, deliberately not forced:**

- Part 1002 — one heading, "Small Business Lending Data Notice", is genuinely
  not a provision anchor.
- Part 1026 — seven anchors interpret *appendices* (Appendix K's total annual
  loan cost equations, Appendices G and H model forms) rather than sections.
  Supporting them needs appendix-level anchoring, which is not yet built.
- Part 1022 has no Official Interpretations in the eCFR text. The report says so
  explicitly rather than printing `0/0 = 100%`.

## Design notes

**Marker ambiguity needs lookahead.** After paragraph `(h)`, a bare `(i)` is
either paragraph (i) — the ninth letter — or romanette (i), the first
sub-sub-item. Both are legal CFR and left context cannot separate them. The
stack applies each reading to a trial and asks which one explains the *next*
marker: `(ii)` proves romanette, `(j)` proves paragraph.

**The hierarchy cycles.** `(a) → (1) → (i) → (A) → (1) → (i) → (A)`. Pinning each
marker kind to one fixed depth makes deep provisions such as
§ 1026.36(f)(3)(ii)(A)(1)(i) collapse back to level 3, collide with an existing
paragraph, and strand every marker after them.

**Not every parenthesis is structure.** `(iii) Placed to the persons described
in § 1006.6(d)(1)(ii) through (vi)` contains one structural marker and four
citations. The classifier only accepts a marker at a position where structure is
possible: start of paragraph, after an em dash, or after a sentence break not
preceded by a referring word.

**Heading level is not reliable across parts.** Part 1006 anchors commentary on
`HD3`; Part 1024 anchors on `HD2` and uses `HD3` twice. Dispatching on the tag
discarded 437 of Reg X's comment paragraphs. Content identifies an anchor, not
depth.

**Commentary binds by foreign key.** Comment `1006.14(b)(2)(i)-1` resolves to
rule node `1006.14(b)(2)(i)` at ingest time, and unresolved targets are reported
loudly. The rule states the requirement abstractly; the commentary carries the
concrete example — "more than seven times within seven consecutive days" — that
usually answers the consumer's actual question. Retrieval needs both, labelled.

## Tests

46 tests. Each regression case is a bug that actually occurred, and each one was
a silent corruption — a citation pointing at the wrong provision while looking
entirely well-formed:

- `(i)` after `(h)` read as the ninth letter, orphaning `(ii)` and `(iii)`
- `(5)` after `(d)(4)(ii)(C)(4)` read at level 2, truncating the path to `(d)(5)`
- `(c)(4)(i) and (ii)` read as a top-level `(ii)` instead of `(c)(4)(ii)`
- `(c)(2)(viii) or (c)(5)` suffix-aligned into the nonsense target `(c)(c)(5)`
- anchor shapes present only outside Part 1006: `§ 1024.35—…`, bare `52(b)(3)(i)`,
  plural `Paragraphs 4(b)(7) and (b)(8)`
