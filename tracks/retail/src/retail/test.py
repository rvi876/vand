"""Inference entrypoint for retail predictions.

Wired as the ``test-retail`` console script (see tracks/retail/pyproject.toml).
Two modes:

  * **Single-method**: run one ``ScoreProducer`` over the test split and
    write its raw scores. Used by per-method validation runs and to
    populate ``runs/test_scores/<method>.csv`` for the ensemble step.

  * **Ensemble apply**: blend already-saved per-method test CSVs using
    frozen weights and write the final submission CSV.

Example::

    uv run test-retail --runtime experiments/configs/runpod.yaml \
                       --method  experiments/configs/methods/dinov2_nn.yaml \
                       --split   test

    uv run test-retail --runtime experiments/configs/runpod.yaml \
                       --ensemble-weights runs/ensemble_weights.json \
                       --ensemble-inputs runs/test_scores/*.csv \
                       --output submissions/prediction_OTS_sub04.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import yaml
from tqdm import tqdm

from ensemble.apply import apply_weights
from methods.base import MethodConfig
from methods.registry import get_method
from retail.dataset import get_inference_dataloader


def _run_single_method(
    runtime: dict,
    method_path: Path,
    split: str,
    output: Path | None,
) -> Path:
    method_raw = yaml.safe_load(method_path.read_text(encoding="utf-8"))
    cfg = MethodConfig(
        name=method_raw["name"],
        image_size=tuple(method_raw.get("image_size", runtime["image_size"])),
        max_references=int(method_raw.get("max_references", runtime["max_references"])),
        device=method_raw.get("device", runtime["device"]),
        extra=method_raw.get("extra", {}),
    )
    method = get_method(cfg)
    method.setup(cfg.device)

    data_root = Path(runtime["data_root"]) / runtime["splits"][split]
    out_dir = Path(runtime["test_scores_dir" if split == "test" else "val_scores_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = output or out_dir / f"{cfg.name}.csv"

    loader = get_inference_dataloader(
        root=data_root,
        split=split,
        batch_size=runtime["batch_size"],
        num_workers=runtime["num_workers"],
        image_size=cfg.image_size,
        max_references=cfg.max_references,
    )

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["capture_id", "pred"])
        for batch in tqdm(loader, desc=f"{cfg.name}/{split}"):
            scores = method.score_batch(batch).cpu().tolist()
            for cid, s in zip(batch.capture_id, scores):
                writer.writerow([cid, f"{float(s):.6f}"])

    return out_path


def main() -> None:
    """Run inference on Kaputt 2 test data and write predictions CSV."""
    p = argparse.ArgumentParser(description="Inference entrypoint for retail predictions.")
    p.add_argument("--runtime", type=Path, default=Path("experiments/configs/runpod.yaml"))
    p.add_argument("--split", choices=["train", "validation", "test"], default="test")

    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--method", type=Path, help="Per-method config YAML (single-method mode).")
    mode.add_argument("--ensemble-weights", type=Path, help="Frozen ensemble weights JSON.")

    p.add_argument("--ensemble-inputs", nargs="+", type=Path, help="Per-method test CSVs for ensemble apply.")
    p.add_argument("--output", type=Path, default=None, help="Output CSV path.")
    args = p.parse_args()

    runtime = yaml.safe_load(args.runtime.read_text(encoding="utf-8"))

    if args.method:
        out = _run_single_method(runtime, args.method, args.split, args.output)
        print(f"Wrote {out}")
    else:
        if not args.ensemble_inputs:
            p.error("--ensemble-weights requires --ensemble-inputs")
        if args.output is None:
            p.error("--ensemble-weights requires --output")
        out = apply_weights(args.ensemble_inputs, args.ensemble_weights, args.output)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
