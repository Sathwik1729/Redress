# Retrieval

Phase 3. Five cumulative configurations, each adding exactly one stage, measured
against ground truth derived from CFPB complaint labels.

```bash
python precompute.py                       # warm the embedding cache
python eval.py --split test                # all five configurations
python eval.py --split test --configs bm25,vector,rrf
python eval.py --split test --limit 60     # subset, for the LLM stages
```

## Ground truth, and what it cannot tell you

The CFPB assigns every complaint a `product` at intake, and which CFR part
governs a product is a matter of statute. A retrieved node counts as relevant
when its part is one of the governing parts. That yields thousands of labelled
queries for free — no annotation.

Three limitations, all of which the eval prints rather than hides:

1. **Part-level, not passage-level.** The metric cannot tell a well-targeted
   paragraph from a badly-targeted one inside the right regulation. This is why
   **R@1 is the headline** and R@10 is nearly useless — with six parts, merely
   touching the right regulation somewhere in ten results clears the bar, and
   R@10 sits near 90% for every configuration.
2. **Mortgage is easier than it looks.** It is the only product with two
   acceptable parts (1024 and 1026), so it gets two chances and scores ~97%
   against a 47–69% field. Its number is not comparable to the others.
3. **Labels reflect where the consumer filed, not what they wrote.** A complaint
   filed under *Debt collection* whose narrative is entirely about fraudulent
   entries on a credit report is labelled 1006 while its content is 1022. This
   puts a ceiling on achievable R@1 that has nothing to do with retrieval.

Products with no confident mapping are excluded rather than guessed — 37 test
queries under "Debt or credit management", which no indexed part governs. A
wrong gold label silently penalises whichever retriever is behaving correctly.

## Results — full test split, n=448

| Configuration | R@1 | R@3 | R@10 | nDCG@10 | MRR | P@10 | p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 50.2% | 72.5% | 90.2% | 0.698 | 0.633 | 0.519 | 0.8 ms |
| Vector only | 53.6% | 72.8% | 85.7% | 0.694 | 0.642 | 0.544 | 1.2 ms |
| RRF hybrid | 52.9% | 73.2% | 89.3% | 0.712 | 0.650 | 0.546 | 2.1 ms |
| **RRF + part filter** | **80.8%** | **85.5%** | 89.5% | **0.849** | **0.836** | **0.805** | 2.6 ms |

**+27.9 points of R@1 over RRF for 0.5 ms.** Exact McNemar on paired outcomes:

| Comparison | wins / losses | p |
|---|---:|---:|
| BM25 vs +filter | 21 / 158 | 3.5e-27 |
| Vector vs +filter | 19 / 141 | 3.2e-24 |
| RRF vs +filter | 12 / 137 | 4.9e-28 |

The filter is the single largest effect in the whole ablation, and it is the one
stage that costs essentially nothing.

Fusion is **not** a clean win. RRF gives up 0.7 points of R@1 to pure dense
retrieval while taking every rank-quality measure — nDCG, MRR, R@3, P@10 — and
recovering the R@10 that dense retrieval loses (89.3% vs 85.7%). If a reranker
sits downstream, recall at depth is what matters and RRF is the right base. If
the top result is consumed directly, dense alone is currently better.

## Results — LLM stages, n=60 subset

The expansion and rerank stages call a local model per query, which is three to
four orders of magnitude slower than the lexical stages, so all five
configurations were re-run over one fixed 60-query subset. Mixing sample sizes
across rows would make the deltas meaningless.

| Configuration | R@1 | R@3 | R@10 | nDCG@10 | MRR | P@10 | p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | **46.7%** | 76.7% | 88.3% | **0.678** | **0.610** | 0.493 | 0.8 ms |
| Vector only | 40.0% | 61.7% | 73.3% | 0.575 | 0.512 | 0.458 | 1.3 ms |
| RRF hybrid | 43.3% | 58.3% | 85.0% | 0.639 | 0.560 | 0.488 | 2.3 ms |
| RRF + expansion | 40.0% | 51.7% | 76.7% | 0.536 | 0.494 | 0.325 | 9,368 ms |
| RRF + expansion + rerank | 28.3% | 56.7% | 88.3% | 0.576 | 0.467 | 0.367 | 32,407 ms |

**Both LLM stages make retrieval worse.** End to end the pipeline loses 18.3
points of R@1 against plain BM25 while costing 40,000x the latency.

Because n=60 is small, each pairwise comparison was checked with an exact
McNemar test on the paired per-query outcomes:

| Comparison | wins / losses | p | verdict |
|---|---:|---:|---|
| BM25 vs +expansion+rerank | 18 / 7 | 0.043 | **significant** |
| RRF vs +expansion | 6 / 4 | 0.754 | not significant |
| RRF vs +expansion+rerank | 16 / 7 | 0.093 | not significant |

So the defensible claims are narrower than the table suggests:

- **Query expansion has no measurable effect.** Its −3.3 points is noise
  (p=0.75). It is not helping, and it costs 9.4 seconds per query.
- **Reranking significantly degrades results relative to BM25** (p=0.043).
  Against RRF the drop is larger in absolute terms but only borderline
  significant at this sample size (p=0.093).
- The rows 1–3 ordering differs between n=448 and n=60 (dense beats BM25 on the
  full split, loses on the subset). That is sampling noise, and it is the reason
  the full split is the number to quote.

**This measures qwen2.5:3b, not the techniques.** A 3B model asked to pick ten
passages of regulatory text out of twenty is a weak reranker, and the result says
so. A proper cross-encoder or a frontier model would plausibly reverse it. What
the experiment does establish is that *this* configuration should not ship, and
that the LLM stages cannot be assumed to help — which is the entire reason for
building the harness before building the agent layer.

Interesting detail: reranking *raises* R@10 (85.0% → 88.3%) while collapsing
R@1. That is the "never drop candidates" fallback working as designed — the
model reorders the pool but cannot lose it, so depth is preserved even when the
model's ordering is bad.

## Finding: fusion can score below both of its inputs

The aggregate hides a category collapse. Per-product R@1 under RRF:

| R@1 | n | Part | Product |
|---:|---:|---|---|
| 0.0% | 41 | 1022 | Credit reporting or other personal consumer reports |
| 25.9% | 27 | 1022 | Credit reporting, credit repair services, … |
| 47.4% | 38 | 1006 | Debt collection |
| 48.8% | 43 | 1005 | Money transfer, virtual currency |
| 49.0% | 49 | 1005 | Prepaid card |
| 52.3% | 44 | 1026 | Credit card |
| 57.5% | 40 | 1005 | Checking or savings account |
| 62.8% | 43 | 1026 | Payday, title, personal loan |
| 64.9% | 37 | 1026 | Vehicle loan or lease |
| 68.8% | 48 | 1026 | Student loan |
| 97.4% | 38 | 1024, 1026 | Mortgage *(two acceptable parts)* |

Credit reporting scores **0.0%**, and it is the largest complaint category in the
real world. Isolating that product:

```
                R@1     top-1 part distribution
  BM25         22.0%    1026:22  1022:9   1005:4  1006:3  1002:2  1024:1
  Vector       14.6%    1026:21  1022:6   1002:5  1005:4  1006:3  1024:2
  RRF           0.0%    1026:24  1002:11  1005:3  1024:2  1006:1   1022:0
```

Fusion scores below both inputs. The mechanism:

```
Rank of the first Reg V node
  bm25     found in top-50: 35/41    median rank 3
  vector   found in top-50: 32/41    median rank 8.5
  rrf      found in top-50: 35/41    median rank 5     <- present, never first

Jaccard overlap of the Reg V nodes each retriever surfaces: 0.08
```

The two retrievers agree that Reg V is relevant and almost never agree on *which
Reg V paragraph*. RRF accumulates mass per document, so a part whose relevance is
spread thinly across many different nodes never concentrates enough on any single
one to reach rank 1. Reg Z, at 6,309 of 10,681 nodes, gets consistent agreement
and takes the slot instead.

Two things followed:

- **Corpus imbalance is a live bias.** Reg Z is 59% of the index; every product
  mapping to 1026 scored 52–69% while Reg V scored 0–26%.
- **The fix is not a better fusion constant.** It is knowing which regulation the
  complaint is about before retrieving from it.

This is also the argument for reporting per-product numbers at all. The
aggregate moved +2.7 points and looked healthy while one category went to zero.

## The fix: predict the part, then retrieve within it

`classify.py` runs k-nearest-neighbour (k=25) over the 2,183 usable train-split
narratives, which are already embedded for retrieval, so the classifier costs one
matrix multiply and no new model. Neighbours vote for *parts* rather than
products, since several products map to one part and the part is what retrieval
needs. Trained on train, thresholded on dev, evaluated once on test.

Selecting a *set* of parts rather than a single one is deliberate: a hard filter
on one wrong part drops that query's recall to zero, and mortgage complaints
legitimately span two parts. The `coverage` dial — the vote mass a selected set
must reach — trades precision against that risk. Swept on dev (n=498):

| coverage | mean parts | set acc | R@1 | nDCG@10 | MRR |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 1.10 | 84.5% | 81.7% | 0.830 | 0.824 |
| **0.65** | **1.35** | **91.2%** | 81.3% | **0.842** | **0.832** |
| 0.80 | 1.57 | 92.6% | 75.1% | 0.804 | 0.785 |
| 0.90 | 1.76 | 94.6% | 70.3% | 0.789 | 0.756 |
| 0.99 | 1.94 | 94.8% | 66.3% | 0.769 | 0.729 |

0.65 wins on nDCG and MRR. It ties 0.50 on R@1 while carrying far better set
accuracy (91.2% vs 84.5%), meaning many fewer catastrophic misses. Wider than
that and the filter stops filtering.

On test at coverage 0.65 the classifier gets **82.4% top-1** and puts the gold
part in its selected set **91.5%** of the time, at 1.38 parts per query.

Per-product R@1, before and after:

| Product | RRF | + filter |
|---|---:|---:|
| Credit reporting or other personal consumer reports | 0.0% | **82.9%** |
| Credit reporting, credit repair services, … | 25.9% | 63.0% |
| Debt collection | 47.4% | 63.2% |
| Money transfer, virtual currency | 48.8% | 86.0% |
| Prepaid card | 49.0% | 79.6% |
| Credit card | 52.3% | 65.9% |
| Checking or savings account | 57.5% | 82.5% |
| Payday, title, personal loan | 62.8% | 81.4% |
| Vehicle loan or lease | 64.9% | 81.1% |
| Student loan | 68.8% | 97.9% |
| Mortgage *(two acceptable parts)* | 97.4% | 97.4% |

### Where the remaining error lives

```
gold part inside the filter       91.5%    <- classifier ceiling
R@1 achieved                      80.8%
R@1 when the filter was correct   88.3%    <- retrieval quality within the right part
R@1 when the filter was wrong      0.0%    (n=38, necessarily zero for a hard filter)
```

The two error sources are now cleanly separated, which is the real value of
adding the stage. 8.5 points are lost to classifier misses, where a hard filter
guarantees failure; 11.7 points are lost inside the correct part, which is a
ranking problem. They call for different fixes, and previously they were
indistinguishable.

### Soft filter versus hard

A soft filter that down-weights rather than excludes was implemented and
measured. It is **indistinguishable from the hard filter** here: identical top-10
for 438 of 448 queries, with only 2 out-of-part documents surfacing across the
whole test set. Every allowed part holds between 449 and 6,309 nodes, so after
the penalty an outsider can never climb into a top-50 cut drawn from that many
in-part candidates. The soft path is kept anyway — it is the graceful-degradation
route once the classifier is asked to discriminate among far more, far smaller
partitions than six CFR parts.

## Design notes

**Why RRF and not a weighted score blend.** BM25 scores are unbounded sums of IDF
terms; cosine similarity is confined to [-1, 1]. A linear blend of the two needs
per-corpus tuning and drifts whenever the term distribution shifts. RRF reads
only positions, so it needs no tuning and one retriever's score inflation cannot
swamp the other. The failure above is not a scaling problem — it is inherent to
per-document rank voting.

**Citation numerals survive tokenization.** `1026.13` stays one token. Splitting
on the period would destroy the single highest-signal term a citation query can
contain.

**Ancestry is prefixed before embedding.** A clause reading "at any unusual time
or place" is meaningless alone; embedded with its subpart and section headings it
is not.

**Everything runs locally.** `nomic-embed-text` for embeddings, `qwen2.5:3b` for
expansion and reranking, both via Ollama. Zero API cost, fully reproducible.
The eval report records which models produced a given table, because the LLM
stages are not comparable across model sizes.

## Operational notes

Two bugs worth remembering, both found the hard way:

- `Embedder.flush()` originally used `np.savez` in place. A reader that opened
  the file mid-write got a `BadZipFile`, and two writers could leave one
  permanently broken. It now writes to a temp file and `os.replace`s it.
- The cache originally flushed only at the very end of a run. Embedding ~14 K
  texts on CPU takes ~35 minutes, so an interruption discarded all of it and a
  long run showed no sign of progress. It now checkpoints every 500 vectors.
