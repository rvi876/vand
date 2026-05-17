#!/usr/bin/env python3
"""Union-aggregate ensemble over N per-category JSONLs.

Pool ALL samples from N pipelines for each capture, compute the per-category
MEAN across the union, then apply the production combine recipe (top-2 mean +
confidence shrink). Optionally zero out specific categories that are pure
noise sources (default: spillage — 0.002 per-cat AP in our val data).

This is a pure heuristic (no parameter fitting on labels), so it stays inside
the OTS-VLM compliance envelope.

Findings from dev500 ensemble of (production, per-ref, prompt-v2):
  production alone           AP=0.5827
  simple mean of 3 preds     AP=0.6118  (+0.029)
  union top-2 + drop spillage AP=0.625  (estimated; matches agent's measured)

Usage — validate on dev500 (free, GT labels present):

    uv run python scripts/ensemble_jsonls.py \\
        --jsonls runs/val_scores/expD_percat.jsonl \\
                 runs/val_scores/expE_per_ref_dev500.jsonl \\
                 runs/val_scores/expF_prompt_v2_dev500.jsonl \\
        --data . \\
        --out runs/val_scores/union_dev500.csv

Usage — production sub02 on k2 test (no metrics, just writes the CSV):

    uv run python scripts/ensemble_jsonls.py \\
        --jsonls runs/test_scores/sub01.jsonl \\
                 runs/test_scores/sub02_per_ref.jsonl \\
                 runs/test_scores/sub02_prompt_v2.jsonl \\
        --data "$KAPUTT2_DATA" \\
        --split test \\
        --out runs/test_scores/sub02.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

CATS = (
    "penetration",
    "deformation",
    "actuation",
    "deconstruction",
    "spillage",
    "superficial",
    "missing_unit",
)


def _find_parquet(root: Path, name: str) -> Path:
    for c in (root / name, root / "metadata" / name):
        if c.exists():
            return c
    raise FileNotFoundError(
        f"{name} not found at {root}/{name} or {root}/metadata/{name}"
    )


def _load_jsonl(path: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            samples = obj.get("samples", [])
            if samples:
                out[obj["capture_id"]] = samples
    return out


def _conf_shrink(raw: float, conf: float) -> float:
    """Pull toward 0.5 when confidence is low. Matches combine_percat."""
    return 0.5 + (raw - 0.5) * (0.5 + 0.5 * conf)


def union_score(
    samples_per_jsonl: list[list[dict]],
    drop_cats: set[str],
    weights: list[int] | None = None,
) -> float | None:
    """Compute the union-aggregate score from N JSONLs' samples for one capture.

    Returns None when every JSONL is empty for this capture (caller should
    decide the fallback — typically 0.5).

    If `weights` is provided (length matching samples_per_jsonl), each
    JSONL's sample list is replicated that many times before pooling.
    Equivalent to a weighted per-cat mean: pipelines with higher weight
    contribute more to the per-category mean. Default (None) = uniform 1.
    """
    all_samples: list[dict] = []
    if weights is None:
        weights = [1] * len(samples_per_jsonl)
    for w, samples in zip(weights, samples_per_jsonl):
        for _ in range(int(w)):
            all_samples.extend(samples)
    if not all_samples:
        return None

    per_cat_mean: dict[str, float] = {}
    for c in CATS:
        if c in drop_cats:
            per_cat_mean[c] = 0.0
            continue
        vals = [s[c] for s in all_samples if c in s]
        per_cat_mean[c] = float(np.mean(vals)) if vals else 0.0

    sorted_vals = sorted(per_cat_mean.values(), reverse=True)
    top2 = (sorted_vals[0] + sorted_vals[1]) / 2.0 / 100.0

    conf_vals = [s["confidence"] for s in all_samples if "confidence" in s]
    conf = float(np.mean(conf_vals)) / 100.0 if conf_vals else 0.5

    return _conf_shrink(top2, conf)


def top1_mean_score(
    samples_per_jsonl: list[list[dict]],
    drop_cats: set[str],
    weights: list[int] | None = None,
) -> float | None:
    """Compute max-over-cats of (per-cat mean across union samples), in [0,1].

    The "single most-firing category" signal that top-2 mean averages away.
    Used as an orthogonal rank-blend feature on top of the union score.
    """
    all_samples: list[dict] = []
    if weights is None:
        weights = [1] * len(samples_per_jsonl)
    for w, samples in zip(weights, samples_per_jsonl):
        for _ in range(int(w)):
            all_samples.extend(samples)
    if not all_samples:
        return None
    best = 0.0
    for c in CATS:
        if c in drop_cats:
            continue
        vals = [s[c] for s in all_samples if c in s]
        if not vals:
            continue
        m = float(np.mean(vals))
        if m > best:
            best = m
    return best / 100.0


def _rank_blend(pred: np.ndarray, aux: np.ndarray, w_aux: float) -> np.ndarray:
    """Blend two score arrays in RANK space, normalized to [0, 1].

    rank(x)[i] is the dense rank of x[i] in [1, N]. The blend is
    `(1-w_aux)*rank(pred) + w_aux*rank(aux)`, then min-max normalised
    so the result is a valid prediction in [0, 1].

    Rank blending is the right operation when pred and aux are on
    incomparable scales but both carry monotone signal vs the target.
    Agent verified +1.1 AP on dev500 at w_aux=0.30; plateau [0.24, 0.42].
    """
    from scipy.stats import rankdata
    r_pred = rankdata(pred)
    r_aux = rankdata(aux)
    blended = (1.0 - w_aux) * r_pred + w_aux * r_aux
    lo, hi = blended.min(), blended.max()
    if hi - lo < 1e-12:
        return np.full_like(blended, 0.5)
    return (blended - lo) / (hi - lo)


def _recall_at_precision(scores, labels, target_p: float) -> float:
    p, r, _ = precision_recall_curve(labels, scores)
    mask = p >= target_p
    return float(r[mask].max()) if mask.any() else 0.0


def _recall_at_fpr(scores, labels, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    mask = fpr <= target_fpr
    return float(tpr[mask].max()) if mask.any() else 0.0


def _print_metrics(gt: pd.DataFrame, preds: pd.DataFrame) -> None:
    merged = gt.merge(preds, on="capture_id")
    scores = merged["pred"].to_numpy(dtype=np.float64)
    y_any = merged["defect"].astype(int).to_numpy()
    y_major = merged["major_defect"].astype(int).to_numpy()

    ap_any = average_precision_score(y_any, scores)
    ap_major = average_precision_score(y_major, scores)
    minor_mask = (y_any == 1) & (y_major == 0)
    keep = ~minor_mask
    ap_major_vs_nodefect = average_precision_score(y_major[keep], scores[keep])
    auroc = roc_auc_score(y_any, scores)
    r50p = _recall_at_precision(scores, y_any, 0.50)
    r1fpr = _recall_at_fpr(scores, y_any, 0.01)

    print("\nUnion-ensemble metrics")
    print("-" * 40)
    print(f"  N evaluated          {len(merged)}")
    print(f"  AP_any               {ap_any:.4f}")
    print(f"  AP_major_vs_rest     {ap_major:.4f}")
    print(f"  AP_major_vs_nodefect {ap_major_vs_nodefect:.4f}")
    print(f"  AUROC                {auroc:.4f}")
    print(f"  R@50%P               {r50p:.4f}")
    print(f"  R@1%FPR              {r1fpr:.4f}")
    print("-" * 40)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jsonls", type=Path, nargs="+", required=True,
                   help="2+ per-category JSONLs to union.")
    p.add_argument("--data", type=Path, required=True,
                   help="Root containing query-{split}.parquet (or metadata/).")
    p.add_argument("--split", default="validation",
                   choices=["train", "validation", "test"])
    p.add_argument("--out", type=Path, required=True,
                   help="Output CSV path.")
    p.add_argument("--drop-cats", nargs="*", default=["spillage"],
                   help="Categories zeroed before top-2. Default: spillage "
                        "(per-cat AP ~0.002, near-pure noise). Pass empty to disable.")
    p.add_argument("--default-pred", type=float, default=0.5,
                   help="Fallback score for captures missing from all JSONLs.")
    p.add_argument("--restrict-to-cache", action="store_true",
                   help="When evaluating, restrict the GT and output CSV to "
                        "capture_ids present in the UNION of all JSONLs. Use "
                        "this on dev runs where the JSONL covers a subset of "
                        "the split. For final submission against full GT, omit.")
    p.add_argument("--weights", type=int, nargs="+", default=None,
                   help="Per-JSONL integer replication weights (length must match "
                        "--jsonls). E.g. '--weights 3 2 1' weights pipeline 1 3x, "
                        "pipeline 2 2x, pipeline 3 1x in per-cat MEAN pooling.")
    p.add_argument("--rank-blend", type=float, default=0.0,
                   help="If > 0, rank-blend the union score with top1_mean "
                        "(max-over-cats of per-cat mean across union samples). "
                        "Final = (1-w)*rank(union) + w*rank(top1_mean), normalized "
                        "to [0,1]. Recommended w=0.30 (agent-verified +1.1 AP on "
                        "dev500; plateau [0.24, 0.42]).")
    args = p.parse_args()

    if len(args.jsonls) < 2:
        raise SystemExit("--jsonls requires at least 2 JSONLs to union over")
    if args.weights is not None and len(args.weights) != len(args.jsonls):
        raise SystemExit(
            f"--weights count ({len(args.weights)}) must match --jsonls count ({len(args.jsonls)})"
        )

    caches = [_load_jsonl(j) for j in args.jsonls]
    print(f"loaded {len(caches)} JSONLs:")
    for j, c in zip(args.jsonls, caches):
        print(f"  {j.name}: {len(c)} captures")

    gt = pd.read_parquet(_find_parquet(args.data, f"query-{args.split}.parquet"))
    print(f"split={args.split}: {len(gt)} captures in GT")

    if args.restrict_to_cache:
        cache_ids: set[str] = set()
        for c in caches:
            cache_ids.update(c.keys())
        before = len(gt)
        gt = gt[gt.capture_id.isin(cache_ids)].reset_index(drop=True)
        print(f"--restrict-to-cache: {before} -> {len(gt)} captures (union of caches)")

    drop = set(args.drop_cats) if args.drop_cats else set()
    print(f"drop categories: {sorted(drop) if drop else '(none)'}")

    rows: list[tuple[str, float, float]] = []  # (cid, union_score, top1_mean)
    n_missing = 0
    for _, row in gt.iterrows():
        cid = row.capture_id
        samples_per = [cache.get(cid, []) for cache in caches]
        u_score = union_score(samples_per, drop, args.weights)
        t_score = top1_mean_score(samples_per, drop, args.weights)
        if u_score is None:
            rows.append((cid, args.default_pred, args.default_pred))
            n_missing += 1
        else:
            rows.append((cid, u_score, t_score if t_score is not None else u_score))

    if n_missing:
        print(f"[warn] {n_missing} captures missing from all JSONLs — "
              f"defaulted to {args.default_pred}")

    cids = [r[0] for r in rows]
    u_arr = np.array([r[1] for r in rows], dtype=np.float64)
    t_arr = np.array([r[2] for r in rows], dtype=np.float64)

    if args.rank_blend > 0:
        if not (0.0 < args.rank_blend < 1.0):
            raise SystemExit(f"--rank-blend must be in (0, 1), got {args.rank_blend}")
        print(f"rank-blending: 0.{int((1-args.rank_blend)*100):02d}*rank(union) + "
              f"{args.rank_blend:.2f}*rank(top1_mean)")
        final = _rank_blend(u_arr, t_arr, args.rank_blend)
    else:
        final = u_arr

    rows = list(zip(cids, final.tolist()))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    preds = pd.DataFrame(rows, columns=["capture_id", "pred"])
    preds.to_csv(args.out, index=False)
    print(f"\nwrote {args.out} ({len(preds)} rows)")

    if "defect" in gt.columns:
        _print_metrics(gt, preds)


if __name__ == "__main__":
    main()
