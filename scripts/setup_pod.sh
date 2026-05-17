#!/usr/bin/env bash
# Bootstrap a fresh RunPod B200 for the OTS-VLM submission.
#
# Assumes Kaputt1 images live at /workspace/kaputt and Kaputt2 images at
# /workspace/kaputt2/data — same layout as the sibling Regular repo.
#
# Symlinks this repo's committed metadata/*.parquet into the image roots
# so the upstream KaputtDataset (which expects query-{split}.parquet next
# to the images) works unmodified.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KAPUTT1_ROOT="${KAPUTT1_ROOT:-/workspace/kaputt}"
KAPUTT2_ROOT="${KAPUTT2_ROOT:-/workspace/kaputt2/data}"

echo "[setup] repo=$REPO_DIR"
echo "[setup] kaputt1=$KAPUTT1_ROOT  kaputt2=$KAPUTT2_ROOT"

# 1. Install uv if missing, then sync workspace.
if ! command -v uv >/dev/null 2>&1; then
  echo "[setup] installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv sync --all-packages

# 2. Symlink the committed parquets into the image roots so the upstream
# KaputtDataset can find them.
mkdir -p "$KAPUTT1_ROOT"
for split in train validation test; do
  for kind in query reference; do
    src="$REPO_DIR/metadata/${kind}-${split}.parquet"
    [[ -f "$src" ]] || continue
    ln -sf "$src" "$KAPUTT1_ROOT/${kind}-${split}.parquet"
  done
done
# Kaputt2 test parquets live under kaputt2/data.
mkdir -p "$KAPUTT2_ROOT"
for kind in query reference; do
  src="$REPO_DIR/metadata/${kind}-test.parquet"
  [[ -f "$src" ]] || continue
  ln -sf "$src" "$KAPUTT2_ROOT/${kind}-test.parquet"
done

# 3. Output dirs.
mkdir -p /workspace/kaputt-runs/{val_scores,test_scores,submissions,weights,vlm_cache}

echo "[setup] done."
echo "[setup] sanity-check: python scripts/eval_subspace_ad.py --help"
