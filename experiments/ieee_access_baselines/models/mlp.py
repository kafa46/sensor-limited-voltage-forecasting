from __future__ import annotations

import torch
import torch.nn as nn

from .base import ModelConfig


class MLPBaseline(nn.Module):
    def __init__(self, cfg: ModelConfig, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        in_dim = cfg.lookback_steps * cfg.input_dim
        out_dim = cfg.horizon_steps * cfg.target_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self.horizon_steps = cfg.horizon_steps
        self.target_dim = cfg.target_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        y = self.net(x.reshape(b, -1))
        return y.view(b, self.horizon_steps, self.target_dim)
