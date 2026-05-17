#!/usr/bin/env bash
# Wrapper around eval_gemini.py for Kaputt2 test inference.
#
# Eliminates the multi-line paste hazard in zsh that turns flags
# (after a newline) into separate not-found commands. Invoke as:
#
#   bash scripts/run_k2_submission.sh smoke   # 5 captures, ~$0.50
#   bash scripts/run_k2_submission.sh full    # 10k captures, ~$350
#
# Override the data root with $KAPUTT2_DATA if your layout differs.

set -euo pipefail

MODE="${1:-smoke}"
KAPUTT2_DATA="${KAPUTT2_DATA:-$HOME/VAND4_Retail_track/data}"

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  echo "ERROR: OPENROUTER_API_KEY is not set." >&2
  exit 1
fi

if [[ ! -f "$KAPUTT2_DATA/query-test.parquet" ]]; then
  echo "ERROR: $KAPUTT2_DATA/query-test.parquet not found." >&2
  echo "Set KAPUTT2_DATA to the directory containing query-test.parquet." >&2
  exit 1
fi

mkdir -p runs/test_scores

case "$MODE" in
  smoke)
    OUT_TAG=smoke
    EXTRA="--limit 5 --workers 5 --samples 1"
    ;;
  full)
    OUT_TAG=sub01
    EXTRA="--workers 250 --samples 3"
    ;;
  *)
    echo "Usage: bash $0 {smoke|full}" >&2
    exit 1
    ;;
esac

CACHE="runs/test_scores/${OUT_TAG}.jsonl"
CSV="runs/test_scores/${OUT_TAG}.csv"

echo "[run_k2_submission] mode=$MODE  data=$KAPUTT2_DATA"
echo "[run_k2_submission] cache=$CACHE  out=$CSV"
echo

uv run python scripts/eval_gemini.py \
  --data "$KAPUTT2_DATA" \
  --split test \
  --enhance \
  --per-category \
  --cache "$CACHE" \
  --out "$CSV" \
  $EXTRA

echo
echo "[run_k2_submission] done.  CSV: $CSV"
if [[ "$MODE" == "full" ]]; then
  echo "[run_k2_submission] next: package + upload"
  echo "  uv run submit-retail package $CSV"
fi
