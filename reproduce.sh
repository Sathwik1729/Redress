#!/usr/bin/env bash
# Reproduce every number in the README from a clean checkout.
#
#   ./reproduce.sh          full run  (~45 min, most of it embedding on CPU)
#   ./reproduce.sh fast     skip embeddings; lexical results and tests only
#
# Requires Ollama with:
#   ollama pull nomic-embed-text
#   ollama pull qwen2.5:3b
set -euo pipefail

MODE="${1:-full}"
PARTS=(1002 1005 1006 1022 1024 1026)

step() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }

step "Unit tests"
python3 -m pytest tests ingest/tests -q

step "Fetching CFR parts (version-pinned)"
python3 ingest/fetch.py

step "Parsing the corpus"
for p in "${PARTS[@]}"; do
  python3 ingest/build.py "ingest/data/title-12-part-$p.xml" --out ingest/out
done

step "Sampling CFPB complaints"
python3 ingest/complaints.py --per-product 300

if [ "$MODE" = "fast" ]; then
  step "Lexical ablation only (no embeddings)"
  python3 eval.py --split test --configs bm25
  echo
  echo "Fast mode done. Run without 'fast' for the full ablation."
  exit 0
fi

step "Embedding corpus and queries (slow: ~35 min on CPU)"
python3 precompute.py

step "Retrieval ablation — the headline table"
python3 eval.py --split test --configs bm25,vector,rrf,rrf_filter_hard

step "Outcome forecast baselines"
python3 eval_outcome.py

step "One analyst brief"
python3 run_council.py --limit 1

cat <<'EOF'

Done. Compare against README.md:
  recall@1   BM25 50.2%  ->  RRF + part filter 80.8%
  nDCG@10    0.698       ->  0.849
Reports are written to reports/ with a UTC timestamp.

Numbers will not match to the last decimal: ingest/complaints.py samples the
live CFPB API, so a later run draws a different set of complaints. The corpus
itself is pinned by date and will match exactly.
EOF
