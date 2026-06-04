#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

MODELS = ["persistence", "cnn1d", "lstm"]
LABELS = {
    "persistence": "Persistence",
    "cnn1d": "CNN1D",
    "lstm": "LSTM",
}
COLORS = {
    "persistence": "#586e75",
    "cnn1d": "#d62728",
    "lstm": "#1f77b4",
}
LINESTYLES = {
    "persistence": "--",
    "cnn1d": "-",
    "lstm": "-",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot horizon-wise MAE curves for selected sparse observation cases."
    )
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="Directory containing inference outputs.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "sample_data", help="Directory containing case sample/full tensors.")
    parser.add_argument("--fig-dir", type=Path, default=ROOT / "figures", help="Directory where the figure will be written.")
    parser.add_argument("--summary-dir", type=Path, default=ROOT / "analysis", help="Directory where the text summary will be written.")
    parser.add_argument("--seed", type=int, default=42, help="Seed suffix used in inference directory names.")
    return parser.parse_args()


def build_cases(data_dir: Path) -> dict[str, dict[str, object]]:
    return {
        "reg_pv_6": {
            "title": "Expanded Sparse Case (reg_pv_6, S = 6)",
            "case_dir": data_dir / "reg_pv_6",
            "run_prefix": "reg_pv_6",
        },
        "reg_3": {
            "title": "Regulator-Only Case (reg_3, S = 3)",
            "case_dir": data_dir / "reg_3",
            "run_prefix": "reg_3",
        },
    }


def horizon_mae(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(y_pred - y_true), axis=(0, 2))


def block_means(values: np.ndarray, block_size: int = 24) -> list[float]:
    return [float(values[i : i + block_size].mean()) for i in range(0, len(values), block_size)]


def main() -> None:
    args = parse_args()
    cases = build_cases(args.data_dir)
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), sharey=True)
    hours = np.arange(1, 97) / 4.0
    summary_lines = ["# Horizon-wise Seed-42 MAE Summary", ""]

    for ax, (case_name, case_cfg) in zip(axes, cases.items()):
        y_true = np.load(Path(case_cfg["case_dir"]) / "y_test.npy", mmap_mode="r")
        summary_lines.append(f"## {case_name}")
        summary_lines.append("")
        summary_lines.append("| Model | 0--6 h | 6--12 h | 12--18 h | 18--24 h |")
        summary_lines.append("|---|---:|---:|---:|---:|")

        for model in MODELS:
            infer_dir = args.runs_dir / f"{case_cfg['run_prefix']}_{model}_seed{args.seed}_infer"
            y_pred = np.load(infer_dir / "pred_test.npy", mmap_mode="r")
            mae_curve = horizon_mae(y_true, y_pred)
            ax.plot(
                hours,
                mae_curve,
                color=COLORS[model],
                linestyle=LINESTYLES[model],
                linewidth=2.6,
                label=LABELS[model],
            )
            blocks = block_means(mae_curve)
            summary_lines.append(
                f"| {LABELS[model]} | "
                + " | ".join(f"{value:.6f}" for value in blocks)
                + " |"
            )

        ax.set_title(str(case_cfg["title"]), fontsize=17, fontweight="bold", pad=12)
        ax.set_xlabel("Forecast Lead Time (h)", fontsize=15)
        ax.set_xlim(0, 24)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.tick_params(axis="both", labelsize=13)
        ax.grid(True, alpha=0.25, linewidth=1.0)
        ax.legend(
            loc="lower right",
            frameon=True,
            facecolor="white",
            edgecolor="#333333",
            framealpha=0.96,
            fontsize=13,
        )
        summary_lines.append("")

    axes[0].set_ylabel("MAE (p.u.)", fontsize=15)
    fig.tight_layout(w_pad=3.0)
    fig.savefig(args.fig_dir / "fig6_horizon_wise_mae.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary_path = args.summary_dir / "horizon_wise_seed42_summary.md"
    summary_path.write_text("\n".join(summary_lines) + "\n")
    print(args.fig_dir / "fig6_horizon_wise_mae.png")
    print(summary_path)


if __name__ == "__main__":
    main()
