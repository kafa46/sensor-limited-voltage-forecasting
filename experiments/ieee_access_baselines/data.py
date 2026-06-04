from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

Split = Literal["train", "val", "test"]


@dataclass(frozen=True)
class DataLoaderConfig:
    batch_size: int = 64
    shuffle_train: bool = True
    num_workers: int = 0
    pin_memory: bool = False
    drop_last_train: bool = False


class VoltageWindowDataset(Dataset):
    """PyTorch dataset for preprocessed IEEE Access window tensors."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        if x.ndim != 3:
            raise ValueError(f"X must be 3D [N, T, F], got shape={x.shape}")
        if y.ndim != 3:
            raise ValueError(f"y must be 3D [N, H, C], got shape={y.shape}")
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"Sample mismatch: X has {x.shape[0]}, y has {y.shape[0]}")

        self.x = x
        self.y = y

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.as_tensor(self.x[idx].copy(), dtype=torch.float32)
        y = torch.as_tensor(self.y[idx].copy(), dtype=torch.float32)
        return x, y


class IEEEAccessCaseDataset(VoltageWindowDataset):
    """Load one split (train/val/test) from a processed IEEE Access case directory."""

    def __init__(self, case_dir: str | Path, split: Split) -> None:
        case_dir = Path(case_dir)
        x_path = case_dir / f"X_{split}.npy"
        y_path = case_dir / f"y_{split}.npy"

        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                f"Missing split files for '{split}' in {case_dir}. "
                f"Expected: {x_path.name}, {y_path.name}"
            )

        x = np.load(x_path, mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        super().__init__(x=x, y=y)

        self.case_dir = case_dir
        self.split = split
        self.x_path = x_path
        self.y_path = y_path



def make_case_dataloaders(
    case_dir: str | Path,
    cfg: DataLoaderConfig = DataLoaderConfig(),
) -> dict[Split, DataLoader]:
    """Build train/val/test DataLoaders from one processed case directory."""

    train_ds = IEEEAccessCaseDataset(case_dir, "train")
    val_ds = IEEEAccessCaseDataset(case_dir, "val")
    test_ds = IEEEAccessCaseDataset(case_dir, "test")

    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=cfg.shuffle_train,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=cfg.drop_last_train,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
    )
    test_dl = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
    )

    return {"train": train_dl, "val": val_dl, "test": test_dl}


if __name__ == "__main__":
    root = Path("sample_data/reg_pv_6")
    dls = make_case_dataloaders(root, DataLoaderConfig(batch_size=128))
    xb, yb = next(iter(dls["train"]))
    print("train batch X:", tuple(xb.shape), xb.dtype)
    print("train batch y:", tuple(yb.shape), yb.dtype)
