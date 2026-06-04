from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

try:
    from .data import DataLoaderConfig, make_case_dataloaders
    from .metrics import ViolationThresholds, compute_eval_metrics
    from .models import CNN1DBaseline, LSTMBaseline, MLPBaseline, ModelConfig, PersistenceBaseline
except ImportError:
    from data import DataLoaderConfig, make_case_dataloaders
    from metrics import ViolationThresholds, compute_eval_metrics
    from models import CNN1DBaseline, LSTMBaseline, MLPBaseline, ModelConfig, PersistenceBaseline


@dataclass
class InferenceConfig:
    case_dir: str
    ckpt: str
    out_dir: str
    model: str = "lstm"
    batch_size: int = 512
    num_workers: int = 0
    device: str = "auto"
    seed: int = 42
    v_under: float = 0.95
    v_over: float = 1.05
    save_preds: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def canonical_model_name(name: str) -> str:
    key = name.lower()
    aliases = {
        "naive": "persistence",
        "cnn": "cnn1d",
        "1dcnn": "cnn1d",
    }
    return aliases.get(key, key)


def build_model_from_args(model_name: str, cfg: ModelConfig, args: argparse.Namespace) -> torch.nn.Module:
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
    pred = torch.cat(preds, dim=0)
    tgt = torch.cat(tgts, dim=0)
    return pred, tgt


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--ckpt", required=True, help="Path to checkpoint file (best.pt or last.pt)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="lstm", choices=["persistence", "naive", "mlp", "cnn1d", "cnn", "1dcnn", "lstm"])
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v-under", type=float, default=0.95)
    ap.add_argument("--v-over", type=float, default=1.05)
    ap.add_argument("--no-save-preds", action="store_true")

    # model-specific args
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
    cfg = InferenceConfig(
        case_dir=args.case_dir,
        ckpt=args.ckpt,
        out_dir=args.out_dir,
        model=args.model,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        seed=args.seed,
        v_under=args.v_under,
        v_over=args.v_over,
        save_preds=(not args.no_save_preds),
    )

    set_seed(cfg.seed)
    device = pick_device(cfg.device)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaders = make_case_dataloaders(
        cfg.case_dir,
        DataLoaderConfig(
            batch_size=cfg.batch_size,
            shuffle_train=False,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last_train=False,
        ),
    )

    xb, yb = next(iter(loaders["test"]))
    mcfg = ModelConfig(
        lookback_steps=xb.shape[1],
        horizon_steps=yb.shape[1],
        input_dim=xb.shape[2],
        target_dim=yb.shape[2],
    )

    model = build_model_from_args(cfg.model, mcfg, args).to(device)

    ckpt = torch.load(cfg.ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    pred, true = collect_predictions(model, loaders["test"], device)

    vth = ViolationThresholds(under=cfg.v_under, over=cfg.v_over)
    test_eval = compute_eval_metrics(pred, true, vth)

    pred_np = pred.detach().cpu().numpy()
    true_np = true.detach().cpu().numpy()

    if cfg.save_preds:
        np.save(out_dir / "pred_test.npy", pred_np)
        np.save(out_dir / "true_test.npy", true_np)

    summary = {
        "config": asdict(cfg),
        "model_config": asdict(mcfg),
        "device": str(device),
        "checkpoint": str(cfg.ckpt),
        "checkpoint_epoch": ckpt.get("epoch", None),
        "test_eval": test_eval,
        "metrics": test_eval,
        "pred_shape": list(pred_np.shape),
        "true_shape": list(true_np.shape),
    }

    (out_dir / "inference_summary.json").write_text(json.dumps(summary, indent=2))
    print("saved:", out_dir / "inference_summary.json")
    if cfg.save_preds:
        print("saved:", out_dir / "pred_test.npy")
        print("saved:", out_dir / "true_test.npy")


if __name__ == "__main__":
    main()
