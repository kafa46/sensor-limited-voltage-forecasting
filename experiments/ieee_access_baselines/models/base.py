from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    lookback_steps: int
    horizon_steps: int
    input_dim: int
    target_dim: int
