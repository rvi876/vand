"""Training entrypoint for the retail track.

We compete in the **Off-the-Shelf VLM** setting, which prohibits weight
updates of any kind. There is therefore nothing to train — this command
is preserved to keep the upstream ``train-retail`` console script wired,
and prints a message explaining the no-op.

If we later split a Regular-track submission (where Kaputt1 fine-tuning
*is* permitted), implement the training loop here. The methods/ adapters
remain inference-only — any learned weights/probes should be saved next
to them and consumed via ``MethodConfig.weights_dir``.
"""

from __future__ import annotations


def main() -> None:
    print(
        "[train-retail] No-op: Off-the-Shelf VLM setting forbids weight updates.\n"
        "Run inference directly with `test-retail` instead.\n"
        "See docs/strategy.md for when (and how) to add a Regular-track training path."
    )


if __name__ == "__main__":
    main()
