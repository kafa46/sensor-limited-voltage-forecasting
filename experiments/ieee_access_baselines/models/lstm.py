from __future__ import annotations

import torch
import torch.nn as nn

from .base import ModelConfig


class LSTMBaseline(nn.Module):
    def __init__(
        self,
        cfg: ModelConfig,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=cfg.input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        mult = 2 if bidirectional else 1
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * mult, cfg.horizon_steps * cfg.target_dim),
        )
        self.horizon_steps = cfg.horizon_steps
        self.target_dim = cfg.target_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        y = self.head(out[:, -1, :])
        return y.view(x.shape[0], self.horizon_steps, self.target_dim)
