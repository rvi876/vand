#!/usr/bin/env python3
"""Run Gemini-3-Pro OTS-VLM on Kaputt1 validation and print all metrics.

Pure API workflow — no GPU required. Run anywhere with images + an OpenRouter
key:

    export OPENROUTER_API_KEY=sk-or-...
    uv run python scripts/eval_gemini.py \\
        --data /workspace/kaputt \\
        --limit 50            # tiny smoke test first

For a real number:

    uv run python scripts/eval_gemini.py \\
        --data /workspace/kaputt \\
        --workers 200 --samples 3

Resumes automatically from ``runs/val_scores/gemini.jsonl``; safe to Ctrl-C
and restart. The CSV at ``runs/val_scores/gemini.csv`` is regenerated from
the cache on every successful run.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm

_repo = Path(__file__).parent.parent
sys.path.insert(0, str(_repo / "methods/src"))

from methods.gemini.client import DEFAULT_MODEL, call_vlm, make_client  # noqa: E402
from methods.gemini.preprocessing import build_composite, enhance_image, masked_crop, to_jpeg_bytes  # noqa: E402
from methods.gemini.prompt import (  # noqa: E402
    build_messages,
    build_messages_composite,
    build_messages_composite_percat,
    build_messages_percat,
    build_messages_percat_detective,
    build_messages_percat_item_aware,
    build_messages_percat_v2,
    combine_percat,
    combine_subscores,
    parse_percat,
    parse_subscores,
)

_PERCAT_PROMPT_BUILDERS = {
    "v1": build_messages_percat,
    "v2": build_messages_percat_v2,
    "detective": build_messages_percat_detective,
    "item_aware": build_messages_percat_item_aware,
}


# --------------------------------------------------------------------------- #
# Metrics — identical to the other eval scripts                                #
# --------------------------------------------------------------------------- #

def _recall_at_precision(scores, labels, target_p: float) -> float:
    p, r, _ = precision_recall_curve(labels, scores)
    mask = p >= target_p
    return float(r[mask].max()) if mask.any() else 0.0


def _recall_at_fpr(scores, labels, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    mask = fpr <= target_fpr
    return float(tpr[mask].max()) if mask.any() else 0.0


def compute_metrics(df: pd.DataFrame) -> dict:
    scores = df["pred"].to_numpy(dtype=np.float64)
    labels_any = df["defect"].astype(int).to_numpy()
    labels_major = df["major_defect"].astype(int).to_numpy()

    minor_mask = (labels_any == 1) & (labels_major == 0)
    keep = ~minor_mask

    return {
        "n_evaluated": int(len(df)),
        "ap_any": float(average_precision_score(labels_any, scores)),
        "ap_major_vs_rest": float(average_precision_score(labels_major, scores)),
        "ap_major_vs_nodefect": float(
            average_precision_score(labels_major[keep], scores[keep])
        ),
        "auroc": float(roc_auc_score(labels_any, scores)),
        "recall_at_50p": _recall_at_precision(scores, labels_any, 0.50),
        "recall_at_1fpr": _recall_at_fpr(scores, labels_any, 0.01),
    }


def print_metrics(metrics: dict) -> None:
    print("\nk1 validation metrics (Gemini OTS-VLM)")
    print("-" * 40)
    print(f"  N evaluated          {metrics['n_evaluated']}")
    print(f"  AP_any               {metrics['ap_any']:.4f}")
    print(f"  AP_major_vs_rest     {metrics['ap_major_vs_rest']:.4f}")
    print(f"  AP_major_vs_nodefect {metrics['ap_major_vs_nodefect']:.4f}")
    print(f"  AUROC                {metrics['auroc']:.4f}")
    print(f"  R@50%P               {metrics['recall_at_50p']:.4f}")
    print(f"  R@1%FPR              {metrics['recall_at_1fpr']:.4f}")
    print("-" * 40)


# --------------------------------------------------------------------------- #
# Path helpers                                                                  #
# --------------------------------------------------------------------------- #

def _find_parquet(data_root: Path, name: str) -> Path:
    """Look for the parquet at data_root/, then data_root/metadata/.

    The committed parquets live under metadata/ in the repo; resolved image
    paths inside them are relative to the repo root, so we let --data point
    at the repo root and search both locations.
    """
    for candidate in (data_root / name, data_root / "metadata" / name):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"{name} not found at {data_root}/{name} or {data_root}/metadata/{name}"
    )


# --------------------------------------------------------------------------- #
# Run metadata                                                                  #
# --------------------------------------------------------------------------- #

def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def _write_meta(
    path: Path,
    *,
    args: argparse.Namespace,
    git_sha: str | None,
    run_started: str,
    run_ended: str,
    totals: dict,
    n_queries: int,
    metrics: dict | None,
) -> None:
    """Sidecar with full run config so two CSVs can be compared honestly."""
    args_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    payload = {
        "run_started": run_started,
        "run_ended": run_ended,
        "host": socket.gethostname(),
        "git_sha": git_sha,
        "n_queries": n_queries,
        "totals": totals,
        "args": args_dict,
        "metrics": metrics,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


# --------------------------------------------------------------------------- #
# JSONL cache                                                                   #
# --------------------------------------------------------------------------- #

def _load_cache(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    out: dict[str, float] = {}
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            out[obj["capture_id"]] = float(obj["pred"])
    return out


def _append_cache(
    path: Path,
    capture_id: str,
    pred: float,
    samples: list[dict] | None = None,
) -> None:
    record: dict = {"capture_id": capture_id, "pred": pred}
    if samples is not None:
        record["samples"] = samples
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


# --------------------------------------------------------------------------- #
# Per-capture work                                                              #
# --------------------------------------------------------------------------- #

def _resolve_mask(data_root: Path, rel: str | None) -> Path | None:
    """Mask paths in the parquet may not be on disk locally. Return None if missing
    so masked_crop falls back to the unmasked RGB crop."""
    if rel is None:
        return None
    p = data_root / rel
    return p if p.exists() else None


def _load_capture(
    row: pd.Series,
    refs: pd.DataFrame,
    data_root: Path,
    image_size: int,
    max_refs: int,
    composite: bool = False,
    enhance: bool = False,
) -> tuple[bytes, list[bytes]]:
    """Returns (query_or_composite_jpeg, ref_jpegs).

    In composite mode, the first element is the stitched composite and the
    second list is empty (refs are baked into the composite).

    When enhance is True, gray-world WB + CLAHE is applied identically to
    query and every ref before any further processing.
    """
    query_img = masked_crop(
        data_root / row.query_crop,
        _resolve_mask(data_root, getattr(row, "query_mask", None)),
        target_size=image_size,
    )
    item_refs = refs[refs.item_identifier == row.item_identifier].head(max_refs)
    ref_imgs = [
        masked_crop(
            data_root / ref.reference_crop,
            _resolve_mask(data_root, getattr(ref, "reference_mask", None)),
            target_size=image_size,
        )
        for _, ref in item_refs.iterrows()
    ]

    if enhance:
        query_img = enhance_image(query_img)
        ref_imgs = [enhance_image(r) for r in ref_imgs]

    if composite:
        comp = build_composite(ref_imgs, query_img)
        return to_jpeg_bytes(comp), []

    return to_jpeg_bytes(query_img), [to_jpeg_bytes(r) for r in ref_imgs]


def _predict_one(
    capture_id: str,
    query_jpeg: bytes,
    ref_jpegs: list[bytes],
    client,
    model: str,
    reasoning_effort: str | None,
    temperature: float | None,
    samples: int,
    composite: bool = False,
    per_category: bool = False,
    per_ref: bool = False,
    prompt_v2: bool = False,
    prompt_variant: str = "v1",
) -> tuple[str, float, dict, list[dict]]:
    """Run inference for one capture and return (cid, score, usage, raw_samples).

    Three orthogonal toggles:
      composite     - stitch all refs+query into one image (--composite)
      per_category  - 7-field per-defect-category prompt (--per-category)
      per_ref       - send ONE API call per reference, with that ref + query
                       (rather than packing all refs into a single call).
                       Replaces temperature-jitter sample diversity with
                       reference-conditioned diversity. Mutually exclusive
                       with composite (composite bakes refs into one image).

    When per_ref is on, the model sees exactly one reference at a time and
    can't get confused about which ref to compare against. Each ref's
    response is parsed and treated as a sample; aggregation downstream is
    unchanged.
    """
    if per_ref and composite:
        raise ValueError("--per-ref and --composite are mutually exclusive")

    if per_category:
        parse_fn = parse_percat
        combine_fn = combine_percat
        # Back-compat: --prompt-v2 flag still works, but --prompt-variant overrides
        variant = prompt_variant if prompt_variant != "v1" else ("v2" if prompt_v2 else "v1")
        build_multi = _PERCAT_PROMPT_BUILDERS.get(variant, build_messages_percat)
        build_composite_fn = build_messages_composite_percat
    else:
        parse_fn = parse_subscores
        combine_fn = combine_subscores
        build_multi = build_messages
        build_composite_fn = build_messages_composite

    # Build the list of (message_set, samples_per_set) tuples to run.
    plan: list[tuple[list[dict], int]] = []
    if per_ref and ref_jpegs:
        for ref_jpeg in ref_jpegs:
            plan.append((build_multi([ref_jpeg], query_jpeg), samples))
    elif composite:
        plan.append((build_composite_fn(query_jpeg), samples))
    else:
        plan.append((build_multi(ref_jpegs, query_jpeg), samples))

    finals: list[float] = []
    per_sample: list[dict] = []
    agg = {"cost": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    last_exc: Exception | None = None
    for messages, n in plan:
        for _ in range(n):
            try:
                text, info = call_vlm(
                    client, messages, model=model,
                    reasoning_effort=reasoning_effort, temperature=temperature,
                )
                sub = parse_fn(text)
                finals.append(combine_fn(sub))
                per_sample.append(sub)
                for k in agg:
                    agg[k] += info.get(k, 0)
            except Exception as exc:
                last_exc = exc
    if not finals:
        raise last_exc if last_exc else RuntimeError("no samples succeeded")
    mean = sum(finals) / len(finals)
    return capture_id, mean, agg, per_sample


# --------------------------------------------------------------------------- #
# Main                                                                          #
# --------------------------------------------------------------------------- #

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path,
                   help="Root with query-validation.parquet + reference-validation.parquet "
                        "(image paths inside are resolved relative to this root).")
    p.add_argument("--cache", type=Path, default=Path("runs/val_scores/gemini.jsonl"))
    p.add_argument("--out", type=Path, default=Path("runs/val_scores/gemini.csv"))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--reasoning", choices=["low", "medium", "high"], default=None)
    p.add_argument("--image-size", type=int, default=1024)
    p.add_argument("--max-refs", type=int, default=3)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--samples", type=int, default=3,
                   help="Independent VLM calls per capture; final = mean of per-sample scores.")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--no-temperature", action="store_true",
                   help="Omit temperature param entirely.")
    p.add_argument("--no-metrics", action="store_true",
                   help="Skip metric computation (e.g. if running on Kaputt2 test).")
    p.add_argument("--capture-ids", type=Path, default=None,
                   help="Optional text file with one capture_id per line. Restrict the run to "
                        "these captures (use with sample_dev_subset.py for fast A/B).")
    p.add_argument("--meta", type=Path, default=None,
                   help="Optional override for the metadata sidecar path. Default: derived "
                        "from --out by swapping the extension to .meta.json.")
    p.add_argument("--composite", action="store_true",
                   help="C1: stitch refs + query into ONE labeled image instead of "
                        "uploading them separately. Usually +3-5 AP.")
    p.add_argument("--enhance", action="store_true",
                   help="T2.2: gray-world WB + CLAHE applied identically to ref+query. "
                        "Cheap universal contrast booster.")
    p.add_argument("--per-category", action="store_true",
                   help="T3.3: ask for 7 per-defect-category sub-scores (one per "
                        "Kaputt category) and take their max. Replaces the 5-field "
                        "generic prompt.")
    p.add_argument("--per-ref", action="store_true",
                   help="Send ONE VLM call per reference image (1 ref + 1 query each) "
                        "instead of packing all refs into a single prompt. Replaces "
                        "temperature-jitter sample diversity with ref-conditioned "
                        "diversity. Mutually exclusive with --composite.")
    p.add_argument("--prompt-v2", action="store_true",
                   help="Use the tightened per-category prompt v2: explicit pose/gravity "
                        "guard on deformation + minor-defect sensitivity lift for "
                        "cardboard/plastic bags. Only meaningful with --per-category. "
                        "Back-compat shorthand for --prompt-variant v2.")
    p.add_argument("--prompt-variant",
                   choices=list(_PERCAT_PROMPT_BUILDERS.keys()),
                   default="v1",
                   help="Per-category prompt variant: v1 (baseline), v2 (anti-pose), "
                        "detective (anti-FN bias), item_aware (product-type-conditioned). "
                        "Overrides --prompt-v2 if both set.")
    p.add_argument("--split", choices=["train", "validation", "test"],
                   default="validation",
                   help="Which Kaputt split to score (parquet filenames + image "
                        "paths derive from this). Default validation.")
    args = p.parse_args()

    queries = pd.read_parquet(_find_parquet(args.data, f"query-{args.split}.parquet"))
    refs = pd.read_parquet(_find_parquet(args.data, f"reference-{args.split}.parquet"))
    print(
        f"split={args.split}  loaded {len(queries)} queries, {len(refs)} reference rows",
        file=sys.stderr,
    )
    # Auto-skip metrics when the GT parquet has no defect column (Kaputt2 test).
    if "defect" not in queries.columns and not args.no_metrics:
        print("[info] no `defect` column in GT — auto-enabling --no-metrics", file=sys.stderr)
        args.no_metrics = True

    if args.capture_ids is not None:
        allowed = {
            line.strip() for line in args.capture_ids.read_text().splitlines() if line.strip()
        }
        before = len(queries)
        queries = queries[queries.capture_id.isin(allowed)].reset_index(drop=True)
        print(
            f"capture-id filter: {before} -> {len(queries)} "
            f"(from {args.capture_ids.name}, {len(allowed)} ids)",
            file=sys.stderr,
        )
        if len(queries) == 0:
            raise SystemExit("--capture-ids filter matched zero rows")

    if args.limit:
        queries = queries.head(args.limit)

    run_started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    git_sha = _git_sha()

    args.cache.parent.mkdir(parents=True, exist_ok=True)
    cache = _load_cache(args.cache)
    print(f"cache hits: {len(cache)} / {len(queries)}", file=sys.stderr)

    todo = queries[~queries.capture_id.isin(cache)].copy()
    print(f"to process: {len(todo)}", file=sys.stderr)

    client = make_client()
    temperature = None if args.no_temperature else args.temperature

    pbar = tqdm(total=len(todo), desc="gemini/val")
    totals = {"cost": 0.0, "prompt_tokens": 0, "completion_tokens": 0,
              "reasoning_tokens": 0, "n": 0, "errors": 0}
    start_t = time.time()

    def _worker(row):
        try:
            qj, rjs = _load_capture(
                row, refs, args.data, args.image_size, args.max_refs,
                composite=args.composite,
                enhance=args.enhance,
            )
            return (*_predict_one(
                row.capture_id, qj, rjs, client, args.model,
                args.reasoning, temperature, args.samples,
                composite=args.composite,
                per_category=args.per_category,
                per_ref=args.per_ref,
                prompt_v2=args.prompt_v2,
                prompt_variant=args.prompt_variant,
            ), None)
        except Exception as exc:
            return row.capture_id, None, None, None, exc

    if len(todo) > 0:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_worker, row) for _, row in todo.iterrows()]
            for fut in as_completed(futures):
                cid, score, info, samples, err = fut.result()
                if err is not None:
                    totals["errors"] += 1
                    tqdm.write(f"[error] {cid}: {err}")
                else:
                    cache[cid] = score
                    _append_cache(args.cache, cid, score, samples=samples)
                    totals["n"] += 1
                    totals["cost"] += info["cost"]
                    totals["prompt_tokens"] += info["prompt_tokens"]
                    totals["completion_tokens"] += info["completion_tokens"]
                    totals["reasoning_tokens"] += info["reasoning_tokens"]
                    if totals["n"] % 50 == 0:
                        elapsed = time.time() - start_t
                        rate = totals["n"] / max(elapsed, 1)
                        pbar.set_postfix(
                            rate=f"{rate*60:.1f}/min",
                            cost=f"${totals['cost']:.2f}",
                            err=totals["errors"],
                        )
                pbar.update(1)
        pbar.close()

    elapsed = time.time() - start_t
    print(
        f"\n[summary] processed {totals['n']} (errors {totals['errors']}) "
        f"in {elapsed:.1f}s  cost=${totals['cost']:.4f}",
        file=sys.stderr,
    )
    if totals["n"]:
        per = totals["cost"] / totals["n"]
        print(f"[summary] avg per call: ${per:.4f} | projected per 10k: ${per*10000:.2f}",
              file=sys.stderr)

    # Write CSV from full cache (in queries-order), default missing to 0.5.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, float]] = []
    for cid in queries.capture_id:
        rows.append((cid, cache[cid] if cid in cache else 0.5))
    pd.DataFrame(rows, columns=["capture_id", "pred"]).to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(rows)} rows)", file=sys.stderr)

    metrics: dict | None = None
    if not args.no_metrics:
        gt = pd.read_parquet(_find_parquet(args.data, f"query-{args.split}.parquet"))
        # Restrict GT to the queries we actually processed (filter + cache).
        gt = gt[gt.capture_id.isin(queries.capture_id)]
        preds = pd.read_csv(args.out)
        merged = gt.merge(preds, on="capture_id")
        merged = merged[merged.capture_id.isin(cache.keys())]
        if len(merged) == 0:
            print(
                "[warn] no overlap between cache and ground truth — no metrics.",
                file=sys.stderr,
            )
        else:
            metrics = compute_metrics(merged)
            print_metrics(metrics)

    # Metadata sidecar — written every time, regardless of metrics.
    meta_path = args.meta or args.out.with_suffix(".meta.json")
    _write_meta(
        meta_path,
        args=args,
        git_sha=git_sha,
        run_started=run_started,
        run_ended=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        totals=totals,
        n_queries=len(queries),
        metrics=metrics,
    )
    print(f"wrote {meta_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
