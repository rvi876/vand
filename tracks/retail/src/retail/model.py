"""Official VAND-2026 retail Model entrypoint.

This thin wrapper preserves the upstream ``nn.Module`` interface while
delegating actual scoring to whichever ``methods.ScoreProducer`` is
selected by config. The single-method path is used for direct submissions;
ensemble blending is done offline by ``ensemble/`` over the per-method CSVs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

from methods.base import MethodConfig
from methods.registry import get_method
from retail.types import RetailInferenceBatch


class Model(nn.Module):
    """Wraps a single ``ScoreProducer`` so it satisfies the upstream contract."""

    def __init__(self, method_config_path: str | Path, device: str = "cuda") -> None:
        super().__init__()
        cfg_raw: dict[str, Any] = yaml.safe_load(Path(method_config_path).read_text(encoding="utf-8"))
        self.config = MethodConfig(
            name=cfg_raw["name"],
            image_size=tuple(cfg_raw.get("image_size", (518, 518))),
            max_references=int(cfg_raw.get("max_references", 3)),
            device=cfg_raw.get("device", device),
            extra=cfg_raw.get("extra", {}),
        )
        self.method = get_method(self.config)
        self._set_up = False

    def setup(self) -> None:
        if not self._set_up:
            self.method.setup(self.config.device)
            self._set_up = True

    @torch.no_grad()
    def forward(self, batch: RetailInferenceBatch) -> torch.Tensor:
        self.setup()
        return self.method.score_batch(batch)
