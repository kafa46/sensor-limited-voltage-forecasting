from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

try:
    from .data import DataLoaderConfig, make_case_dataloaders
    from .metrics import ViolationThresholds, compute_eval_metrics
    from .models import CNN1DBaseline, LSTMBaseline, MLPBaseline, ModelConfig, PersistenceBaseline
except ImportError:
    from data import DataLoaderConfig, make_case_dataloaders
    from metrics import ViolationThresholds, compute_eval_metrics
    from models import CNN1DBaseline, LSTMBaseline, MLPBaseline, ModelConfig, PersistenceBaseline


@dataclass
class TrainConfig:
    case_dir: str
    run_dir: str
    model: str = "lstm"
    batch_size: int = 128
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 0.0
    seed: int = 42
    num_workers: int = 0
    device: str = "auto"
    v_under: float = 0.95
    v_over: float = 1.05
    no_tqdm: bool = False
    log_each_epoch: bool = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def rmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((pred - target) ** 2))


def canonical_model_name(name: str) -> str:
    key = name.lower()
    aliases = {
        "naive": "persistence",
        "cnn": "cnn1d",
        "1dcnn": "cnn1d",
    }
    return aliases.get(key, key)


def build_model_from_args(model_name: str, cfg: ModelConfig, args: argparse.Namespace) -> nn.Module:
    if model_name == "persistence":
        return PersistenceBaseline(cfg)
    if model_name == "mlp":
        return MLPBaseline(cfg, hidden_dim=args.mlp_hidden_dim, dropout=args.mlp_dropout)
    if model_name == "cnn1d":
        return CNN1DBaseline(
            cfg,
            channels=args.cnn_channels,
            kernel_size=args.cnn_kernel_size,
            dropout=args.cnn_dropout,
        )
    if model_name == "lstm":
        return LSTMBaseline(
            cfg,
            hidden_size=args.lstm_hidden_size,
            num_layers=args.lstm_num_layers,
            dropout=args.lstm_dropout,
            bidirectional=args.lstm_bidirectional,
        )
    raise ValueError(f"Unknown model name: {model_name}")


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_mae = 0.0
    total_rmse = 0.0
    total_n = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        pred = model(xb)
        loss = criterion(pred, yb)

        if is_train:
            loss.backward()
            optimizer.step()

        b = xb.shape[0]
        total_n += b
        total_loss += loss.item() * b
        total_mae += torch.mean(torch.abs(pred - yb)).item() * b
        total_rmse += rmse(pred, yb).item() * b

    return {
        "loss": total_loss / total_n,
        "mae": total_mae / total_n,
        "rmse": total_rmse / total_n,
    }


def collect_predictions(model, loader, device):
    model.eval()
    preds = []
    tgts = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            yp = model(xb)
            preds.append(yp)
            tgts.append(yb)
    return torch.cat(preds, dim=0), torch.cat(tgts, dim=0)


def save_checkpoint(path: Path, model, optimizer, epoch: int, metrics: dict):
    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "metrics": metrics,
    }
    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(ckpt, path)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model", default="lstm", choices=["persistence", "naive", "mlp", "cnn1d", "cnn", "1dcnn", "lstm"])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--v-under", type=float, default=0.95)
    ap.add_argument("--v-over", type=float, default=1.05)
    ap.add_argument("--no-tqdm", action="store_true", help="Disable epoch-level tqdm progress bar")
    ap.add_argument("--log-each-epoch", action="store_true", help="Print one log line per epoch")

    # model-specific args (kept explicit for readability)
    ap.add_argument("--mlp-hidden-dim", type=int, default=256)
    ap.add_argument("--mlp-dropout", type=float, default=0.1)
    ap.add_argument("--cnn-channels", type=int, default=64)
    ap.add_argument("--cnn-kernel-size", type=int, default=5)
    ap.add_argument("--cnn-dropout", type=float, default=0.1)
    ap.add_argument("--lstm-hidden-size", type=int, default=128)
    ap.add_argument("--lstm-num-layers", type=int, default=2)
    ap.add_argument("--lstm-dropout", type=float, default=0.1)
    ap.add_argument("--lstm-bidirectional", action="store_true")

    args = ap.parse_args()
    args.model = canonical_model_name(args.model)
    return args


def main() -> None:
    args = parse_args()

    cfg = TrainConfig(
        case_dir=args.case_dir,
        run_dir=args.run_dir,
        model=args.model,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        num_workers=args.num_workers,
        device=args.device,
        v_under=args.v_under,
        v_over=args.v_over,
        no_tqdm=args.no_tqdm,
        log_each_epoch=args.log_each_epoch,
    )

    set_seed(cfg.seed)
    device = pick_device(cfg.device)

    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    loaders = make_case_dataloaders(
        cfg.case_dir,
        DataLoaderConfig(
            batch_size=cfg.batch_size,
            shuffle_train=True,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last_train=False,
        ),
    )

    xb, yb = next(iter(loaders["train"]))
    mcfg = ModelConfig(
        lookback_steps=xb.shape[1],
        horizon_steps=yb.shape[1],
        input_dim=xb.shape[2],
        target_dim=yb.shape[2],
    )

    model = build_model_from_args(cfg.model, mcfg, args).to(device)
    criterion = nn.MSELoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay) if params else None

    vth = ViolationThresholds(under=cfg.v_under, over=cfg.v_over)

    history = []
    best_val = float("inf")
    best_epoch = -1

    t0 = time.time()
    epoch_iter = tqdm(range(1, cfg.epochs + 1), desc="epochs", disable=cfg.no_tqdm)
    for epoch in epoch_iter:
        train_m = run_epoch(model, loaders["train"], criterion, device, optimizer=optimizer)
        val_m = run_epoch(model, loaders["val"], criterion, device, optimizer=None)

        rec = {"epoch": epoch, "train": train_m, "val": val_m}
        history.append(rec)

        save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, rec)

        if val_m["mae"] < best_val:
            best_val = val_m["mae"]
            best_epoch = epoch
            save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, rec)

        epoch_iter.set_postfix(
            train_mae=f"{train_m['mae']:.4f}",
            val_mae=f"{val_m['mae']:.4f}",
            val_rmse=f"{val_m['rmse']:.4f}",
        )

        if cfg.log_each_epoch:
            print(
                f"epoch {epoch:03d} | "
                f"train mae {train_m['mae']:.6f} rmse {train_m['rmse']:.6f} | "
                f"val mae {val_m['mae']:.6f} rmse {val_m['rmse']:.6f}"
            )

    best_ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])

    val_pred, val_true = collect_predictions(model, loaders["val"], device)
    test_pred, test_true = collect_predictions(model, loaders["test"], device)

    val_eval = compute_eval_metrics(val_pred, val_true, vth)
    test_eval = compute_eval_metrics(test_pred, test_true, vth)

    summary = {
        "config": asdict(cfg),
        "model_config": asdict(mcfg),
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_mae": best_val,
        "val_eval": val_eval,
        "test_eval": test_eval,
        "elapsed_sec": time.time() - t0,
    }

    (run_dir / "metrics.json").write_text(json.dumps(history, indent=2))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("saved:", run_dir / "best.pt")
    print("saved:", run_dir / "last.pt")
    print("saved:", run_dir / "metrics.json")
    print("saved:", run_dir / "summary.json")


if __name__ == "__main__":
    main()
