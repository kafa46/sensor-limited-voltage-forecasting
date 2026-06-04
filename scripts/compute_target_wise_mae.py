#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
DATA_DIR = ROOT / "sample_data"
OUT_DIR = ROOT / "analysis"

CASES = {
    "reg_pv_6": {
        "case_dir": DATA_DIR / "reg_pv_6",
        "run_prefix": "reg_pv_6",
    },
    "reg_3": {
        "case_dir": DATA_DIR / "reg_3",
        "run_prefix": "reg_3",
    },
}
MODELS = ["persistence", "cnn1d", "lstm"]
LABELS = {"persistence": "Persistence", "cnn1d": "CNN1D", "lstm": "LSTM"}
TARGETS = ["Bus 49", "Bus 64", "Bus 66"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# Target-wise Seed-42 MAE Summary", ""]
    rows: list[tuple[str, str, list[float]]] = []

    for case_name, cfg in CASES.items():
        y_true = np.load(cfg["case_dir"] / "y_test.npy", mmap_mode="r")
        lines.append(f"## {case_name}")
        lines.append("")
        lines.append("| Model | Bus 49 | Bus 64 | Bus 66 | Mean |")
        lines.append("|---|---:|---:|---:|---:|")
        for model in MODELS:
            pred_path = RUNS_DIR / f"{cfg['run_prefix']}_{model}_seed42_infer" / "pred_test.npy"
            y_pred = np.load(pred_path, mmap_mode="r")
            target_mae = np.mean(np.abs(y_pred - y_true), axis=(0, 1))
            rows.append((case_name, LABELS[model], [float(v) for v in target_mae]))
            lines.append(
                f"| {LABELS[model]} | "
                + " | ".join(f"{value:.6f}" for value in target_mae)
                + f" | {float(target_mae.mean()):.6f} |"
            )
        lines.append("")

    (OUT_DIR / "target_wise_seed42_summary.md").write_text("\n".join(lines) + "\n")
    print(OUT_DIR / "target_wise_seed42_summary.md")
    for case_name, model, values in rows:
        print(case_name, model, " ".join(f"{v:.6f}" for v in values))


if __name__ == "__main__":
    main()
