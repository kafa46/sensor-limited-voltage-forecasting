from __future__ import annotations

import torch
import torch.nn as nn

from .base import ModelConfig


class PersistenceBaseline(nn.Module):
    """Repeat the last observed input step over the forecast horizon."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.horizon_steps = cfg.horizon_steps
        self.proj = nn.Identity() if cfg.input_dim == cfg.target_dim else nn.Linear(cfg.input_dim, cfg.target_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last = x[:, -1, :]
        last_t = self.proj(last)
        return last_t.unsqueeze(1).repeat(1, self.horizon_steps, 1)
