from __future__ import annotations

import torch
import torch.nn as nn

from .base import ModelConfig


class CNN1DBaseline(nn.Module):
    def __init__(self, cfg: ModelConfig, channels: int = 64, kernel_size: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.backbone = nn.Sequential(
            nn.Conv1d(cfg.input_dim, channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels, cfg.horizon_steps * cfg.target_dim),
        )
        self.horizon_steps = cfg.horizon_steps
        self.target_dim = cfg.target_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x.transpose(1, 2))
        y = self.head(z)
        return y.view(x.shape[0], self.horizon_steps, self.target_dim)
