#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

CASES = [
    ("reg_pv_6", "reg_pv_6\n(S = 6)"),
    ("reg_3", "reg_3\n(S = 3)"),
]
MODELS = ["persistence", "mlp", "cnn1d", "lstm"]
LABELS = {
    "persistence": "Persistence",
    "mlp": "MLP",
    "cnn1d": "CNN1D",
    "lstm": "LSTM",
}
COLORS = {
    "persistence": "#586e75",
    "mlp": "#d62728",
    "cnn1d": "#1f77b4",
    "lstm": "#2ca02c",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot seed-42 test MAE by observation case and baseline model."
    )
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="Directory containing trained run summaries.")
    parser.add_argument("--fig-dir", type=Path, default=ROOT / "figures", help="Directory where the figure will be written.")
    parser.add_argument("--seed", type=int, default=42, help="Seed suffix used in run directory names.")
    return parser.parse_args()


def load_mae(runs_dir: Path, case_prefix: str, model: str, seed: int) -> float:
    summary_path = runs_dir / f"{case_prefix}_{model}_seed{seed}" / "summary.json"
    data = json.loads(summary_path.read_text())
    return float(data["test_eval"]["mae"])


def main() -> None:
    args = parse_args()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.2, 5.8))

    x = np.arange(len(CASES))
    width = 0.18

    for idx, model in enumerate(MODELS):
        values = [load_mae(args.runs_dir, case_prefix, model, args.seed) for case_prefix, _ in CASES]
        ax.bar(
            x + (idx - 1.5) * width,
            values,
            width=width,
            color=COLORS[model],
            label=LABELS[model],
            edgecolor="white",
            linewidth=0.8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in CASES], fontsize=14)
    ax.set_ylabel("Test MAE (p.u.)", fontsize=15)
    ax.tick_params(axis="y", labelsize=13)
    ax.grid(axis="y", alpha=0.25, linewidth=1.0)
    ax.legend(frameon=True, ncol=4, loc="upper right", fontsize=12)
    ax.set_ylim(0, 0.04)

    fig.tight_layout()
    out = args.fig_dir / "fig4_test_mae_by_case_model.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
