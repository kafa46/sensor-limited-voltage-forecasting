#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

CASES = [
    ("reg_pv_6", "reg_pv_6", "o"),
    ("reg_3", "reg_3", "s"),
]
MODELS = ["persistence", "mlp", "cnn1d", "lstm"]
COLORS = {
    "persistence": "#586e75",
    "mlp": "#d62728",
    "cnn1d": "#1f77b4",
    "lstm": "#2ca02c",
}
LABELS = {
    "persistence": "Persistence",
    "mlp": "MLP",
    "cnn1d": "CNN1D",
    "lstm": "LSTM",
}
LABEL_POSITIONS = {
    ("reg_pv_6", "mlp"): (28.0, 0.0360),
    ("reg_3", "mlp"): (16.5, 0.0260),
    ("reg_3", "persistence"): (28.5, 0.0245),
    ("reg_pv_6", "persistence"): (34.0, 0.0158),
    ("reg_pv_6", "cnn1d"): (47.0, 0.0068),
    ("reg_3", "cnn1d"): (50.0, 0.0132),
    ("reg_pv_6", "lstm"): (64.0, 0.0240),
    ("reg_3", "lstm"): (63.5, 0.0115),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot runtime-versus-accuracy tradeoff from trained run summaries."
    )
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="Directory containing trained run summaries.")
    parser.add_argument("--fig-dir", type=Path, default=ROOT / "figures", help="Directory where the figure will be written.")
    parser.add_argument("--seed", type=int, default=42, help="Seed suffix used in run directory names.")
    return parser.parse_args()


def load_row(runs_dir: Path, case_prefix: str, model: str, seed: int) -> dict[str, float]:
    path = runs_dir / f"{case_prefix}_{model}_seed{seed}" / "summary.json"
    data = json.loads(path.read_text())
    return {
        "elapsed": float(data["elapsed_sec"]),
        "mae": float(data["test_eval"]["mae"]),
    }


def main() -> None:
    args = parse_args()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(12.5, 7.0))

    for case_prefix, case_label, marker in CASES:
        for model in MODELS:
            row = load_row(args.runs_dir, case_prefix, model, args.seed)
            ax.scatter(
                row["elapsed"],
                row["mae"],
                s=150,
                marker=marker,
                color=COLORS[model],
                edgecolor="white",
                linewidth=1.2,
                zorder=3,
            )
            label_x, label_y = LABEL_POSITIONS[(case_prefix, model)]
            ax.annotate(
                f"{case_label}-{LABELS[model]}",
                (row["elapsed"], row["mae"]),
                xytext=(label_x, label_y),
                textcoords="data",
                fontsize=13,
                color="#111111",
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#555555",
                    "lw": 0.95,
                    "shrinkA": 2,
                    "shrinkB": 6,
                    "connectionstyle": "arc3,rad=0.0",
                },
                zorder=4,
            )

    ax.set_xlabel("Training Time (s)", fontsize=16)
    ax.set_ylabel("Test MAE (p.u.)", fontsize=16)
    ax.set_xlim(5, 84)
    ax.set_ylim(0.0032, 0.0400)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, alpha=0.25, linewidth=1.0)

    model_handles = [
        ax.scatter([], [], s=120, marker="o", color=COLORS[m], edgecolor="white", linewidth=1.2, label=LABELS[m])
        for m in MODELS
    ]
    case_handles = [
        ax.scatter([], [], s=120, marker=marker, color="#888888", edgecolor="white", linewidth=1.2, label=case_label)
        for _, case_label, marker in CASES
    ]
    leg1 = ax.legend(handles=model_handles, loc="upper right", frameon=True, fontsize=13, title="Model", title_fontsize=13)
    ax.add_artist(leg1)
    ax.legend(handles=case_handles, loc="center right", bbox_to_anchor=(0.98, 0.58), frameon=True, fontsize=13, title="Case", title_fontsize=13)

    fig.tight_layout()
    out = args.fig_dir / "runtime_vs_test_mae.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
