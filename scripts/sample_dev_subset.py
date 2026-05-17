#!/usr/bin/env python3
"""Stratified-sample a fixed-seed dev subset of Kaputt1 validation capture_ids.

Why: full k1 val is ~thousands of captures and a few dollars per run. For
prompt/preprocessing A/B we want a small, stable subset that's representative
across defect levels so AP_any reflects the real signal — not just whichever
captures happened to land in the slice.

Strategy: stratify by (defect, major_defect) cells:

    (0, 0)  no defect             — negatives
    (1, 0)  minor defect          — easy false-negatives
    (1, 1)  major defect          — should be obvious

Proportions are preserved from the full split, so AP on the subset is an
unbiased estimator of AP on full val (modulo subset-size variance).

Usage:

    uv run python scripts/sample_dev_subset.py \\
        --data /workspace/kaputt --n 500 --seed 42 \\
        --out runs/dev500_capture_ids.txt
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path,
                   help="Root containing query-validation.parquet.")
    p.add_argument("--n", type=int, default=500,
                   help="Total subset size (split proportionally across strata).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True,
                   help="Output text file, one capture_id per line.")
    args = p.parse_args()

    name = "query-validation.parquet"
    parquet_path = None
    for candidate in (args.data / name, args.data / "metadata" / name):
        if candidate.exists():
            parquet_path = candidate
            break
    if parquet_path is None:
        raise SystemExit(
            f"{name} not found at {args.data}/{name} or {args.data}/metadata/{name}"
        )
    gt = pd.read_parquet(parquet_path)
    if "capture_id" not in gt.columns:
        raise SystemExit("query-validation.parquet missing 'capture_id'")

    df = gt[["capture_id", "defect", "major_defect"]].copy()
    df["defect"] = df["defect"].astype(int)
    df["major_defect"] = df["major_defect"].astype(int)
    df["stratum"] = list(zip(df["defect"], df["major_defect"]))

    counts = Counter(df["stratum"])
    total = len(df)

    target_per_stratum: dict[tuple[int, int], int] = {}
    remaining = args.n
    strata_sorted = sorted(counts, key=lambda s: -counts[s])
    for i, s in enumerate(strata_sorted):
        if i == len(strata_sorted) - 1:
            target_per_stratum[s] = remaining
        else:
            n_s = int(round(args.n * counts[s] / total))
            n_s = max(1, min(n_s, counts[s]))
            target_per_stratum[s] = n_s
            remaining -= n_s

    rng = np.random.default_rng(args.seed)
    picks: list[str] = []
    for s, n_s in target_per_stratum.items():
        pool = df.loc[df["stratum"] == s, "capture_id"].to_numpy()
        n_take = min(n_s, len(pool))
        idx = rng.choice(len(pool), size=n_take, replace=False)
        picks.extend(pool[idx].tolist())

    picks.sort()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(picks) + "\n")

    sub = df[df["capture_id"].isin(set(picks))]
    print(f"wrote {len(picks)} capture_ids to {args.out}")
    print("Per-stratum (defect, major_defect):")
    full_counts = counts
    sub_counts = Counter(sub["stratum"])
    for s in sorted(full_counts):
        full_pct = 100 * full_counts[s] / total
        sub_pct = 100 * sub_counts[s] / max(len(sub), 1)
        print(
            f"  {s}: full={full_counts[s]} ({full_pct:.1f}%)  "
            f"subset={sub_counts[s]} ({sub_pct:.1f}%)"
        )


if __name__ == "__main__":
    main()
