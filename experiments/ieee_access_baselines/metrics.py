from __future__ import annotations

from dataclasses import dataclass, asdict

import torch


@dataclass(frozen=True)
class ViolationThresholds:
    under: float = 0.95
    over: float = 1.05


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(pred - target))


def rmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((pred - target) ** 2))


def violation_masks(y: torch.Tensor, th: ViolationThresholds):
    under = y < th.under
    over = y > th.over
    any_v = under | over
    return under, over, any_v


def masked_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if torch.count_nonzero(mask) == 0:
        return torch.tensor(0.0, device=pred.device)
    err = torch.abs(pred - target)
    return err[mask].mean()


def masked_rmse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if torch.count_nonzero(mask) == 0:
        return torch.tensor(0.0, device=pred.device)
    se = (pred - target) ** 2
    return torch.sqrt(se[mask].mean())


def classification_stats(pred_flag: torch.Tensor, true_flag: torch.Tensor):
    tp = torch.count_nonzero(pred_flag & true_flag).item()
    fp = torch.count_nonzero(pred_flag & ~true_flag).item()
    fn = torch.count_nonzero(~pred_flag & true_flag).item()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def compute_eval_metrics(pred: torch.Tensor, target: torch.Tensor, th: ViolationThresholds):
    # base
    out = {
        "mae": mae(pred, target).item(),
        "rmse": rmse(pred, target).item(),
        "max_abs_error": torch.max(torch.abs(pred - target)).item(),
    }

    # quantiles
    abs_err = torch.abs(pred - target).reshape(-1)
    out["p95_abs_error"] = torch.quantile(abs_err, 0.95).item()
    out["p99_abs_error"] = torch.quantile(abs_err, 0.99).item()

    # violation masks on ground truth
    u_true, o_true, a_true = violation_masks(target, th)

    out["violation_count"] = int(torch.count_nonzero(a_true).item())
    out["under_count"] = int(torch.count_nonzero(u_true).item())
    out["over_count"] = int(torch.count_nonzero(o_true).item())

    out["violation_mae"] = masked_mae(pred, target, a_true).item()
    out["violation_rmse"] = masked_rmse(pred, target, a_true).item()
    out["under_violation_mae"] = masked_mae(pred, target, u_true).item()
    out["under_violation_rmse"] = masked_rmse(pred, target, u_true).item()
    out["over_violation_mae"] = masked_mae(pred, target, o_true).item()
    out["over_violation_rmse"] = masked_rmse(pred, target, o_true).item()

    # classification (predicted violation flag vs true violation flag)
    u_pred = pred < th.under
    o_pred = pred > th.over
    a_pred = u_pred | o_pred

    out["violation_cls"] = classification_stats(a_pred, a_true)
    out["under_cls"] = classification_stats(u_pred, u_true)
    out["over_cls"] = classification_stats(o_pred, o_true)

    out["thresholds"] = asdict(th)
    return out
