#!/usr/bin/env python3
import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "datasets" / "interim"
PROCESSED = ROOT / "datasets" / "processed" / "ieee_access"

V_A_PATH = INTERIM / "matrices" / "V_A.npy"
SIGNAL_TABLE = INTERIM / "metadata" / "signal_table.csv"

LOOKBACK = 576
HORIZON = 96
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

CASES = [
    {
        "case_name": "reg_1",
        "sensor_nodes": ["150r"],
        "target_nodes": ["49", "64", "66"],
    },
    {
        "case_name": "reg_3",
        "sensor_nodes": ["150r", "9r", "25r"],
        "target_nodes": ["49", "64", "66"],
    },
    {
        "case_name": "pv_3",
        "sensor_nodes": ["18", "47", "54"],
        "target_nodes": ["49", "64", "66"],
    },
    {
        "case_name": "reg_pv_6",
        "sensor_nodes": ["150r", "9r", "25r", "18", "47", "54"],
        "target_nodes": ["49", "64", "66"],
    },
]


def load_signal_table():
    rows = []
    with SIGNAL_TABLE.open("r", newline="") as f:
        for row in csv.DictReader(f):
            if row["source_file"] != "VLine_A_with_header.csv":
                continue
            rows.append(
                {
                    "signal_id": row["signal_id"],
                    "column_name": row["column_name"],
                    "column_index": int(row["column_index"]) - 1,
                }
            )
    return rows


def resolve_node_to_col(token, rows):
    # 1) exact match
    for r in rows:
        if r["column_name"] == token:
            return r

    # 2) primary bus-like exact prefix (e.g., 49 -> 49.1.2.3)
    primary_pat = re.compile(rf"^{re.escape(token)}\.\d")
    primary = [r for r in rows if primary_pat.match(r["column_name"]) and not r["column_name"].startswith(("x", "sx"))]
    if primary:
        primary.sort(key=lambda x: len(x["column_name"]))
        return primary[0]

    # 3) regulator-like fallback (e.g., 9r -> 9r.1)
    reg_pat = re.compile(rf"^{re.escape(token)}(?:\.|$)")
    reg = [r for r in rows if reg_pat.match(r["column_name"])]
    if reg:
        reg.sort(key=lambda x: len(x["column_name"]))
        return reg[0]

    return None


def build_windows(vmat, input_cols, target_cols):
    t = vmat.shape[0]
    n_samples = t - LOOKBACK - HORIZON + 1
    if n_samples <= 0:
        raise ValueError("Not enough timesteps for the configured lookback/horizon")

    x = np.empty((n_samples, LOOKBACK, len(input_cols)), dtype=np.float32)
    y = np.empty((n_samples, HORIZON, len(target_cols)), dtype=np.float32)

    for i in range(n_samples):
        x[i] = vmat[i : i + LOOKBACK, input_cols]
        y[i] = vmat[i + LOOKBACK : i + LOOKBACK + HORIZON, target_cols]

    return x, y


def split_xy(x, y):
    n = x.shape[0]
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    n_test = n - n_train - n_val

    x_train = x[:n_train]
    y_train = y[:n_train]

    x_val = x[n_train : n_train + n_val]
    y_val = y[n_train : n_train + n_val]

    x_test = x[n_train + n_val :]
    y_test = y[n_train + n_val :]

    return {
        "X_train": x_train,
        "y_train": y_train,
        "X_val": x_val,
        "y_val": y_val,
        "X_test": x_test,
        "y_test": y_test,
        "counts": {"total": n, "train": n_train, "val": n_val, "test": n_test},
    }


def write_yaml_config(path, case, resolved_sensors, resolved_targets, shapes, counts):
    lines = [
        f"case_name: {case['case_name']}",
        "resolution_minutes: 15",
        f"lookback_steps: {LOOKBACK}",
        f"horizon_steps: {HORIZON}",
        "input_feature: V",
        "source_matrix: datasets/interim/matrices/V_A.npy",
        "sensor_nodes_requested:",
    ]
    for n in case["sensor_nodes"]:
        lines.append(f"  - {n}")

    lines.append("sensor_columns_resolved:")
    for r in resolved_sensors:
        lines.append(f"  - request: {r['request']}")
        lines.append(f"    column_name: {r['column_name']}")
        lines.append(f"    column_index_0based: {r['column_index']}")

    lines.append("target_nodes_requested:")
    for n in case["target_nodes"]:
        lines.append(f"  - {n}")

    lines.append("target_columns_resolved:")
    for r in resolved_targets:
        lines.append(f"  - request: {r['request']}")
        lines.append(f"    column_name: {r['column_name']}")
        lines.append(f"    column_index_0based: {r['column_index']}")

    lines.extend(
        [
            "split:",
            f"  train: {TRAIN_RATIO}",
            f"  val: {VAL_RATIO}",
            f"  test: {TEST_RATIO}",
            "sample_counts:",
            f"  total: {counts['total']}",
            f"  train: {counts['train']}",
            f"  val: {counts['val']}",
            f"  test: {counts['test']}",
            "tensor_shapes:",
        ]
    )
    for k, v in shapes.items():
        lines.append(f"  {k}: {list(v)}")

    path.write_text("\n".join(lines) + "\n")


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    signal_rows = load_signal_table()
    vmat = np.load(V_A_PATH, mmap_mode="r")

    summary = {}

    for case in CASES:
        case_dir = PROCESSED / case["case_name"]
        case_dir.mkdir(parents=True, exist_ok=True)

        resolved_sensors = []
        input_cols = []
        for s in case["sensor_nodes"]:
            r = resolve_node_to_col(s, signal_rows)
            if r is None:
                raise ValueError(f"Could not resolve sensor node: {s}")
            resolved_sensors.append({"request": s, **r})
            input_cols.append(r["column_index"])

        resolved_targets = []
        target_cols = []
        for t in case["target_nodes"]:
            r = resolve_node_to_col(t, signal_rows)
            if r is None:
                raise ValueError(f"Could not resolve target node: {t}")
            resolved_targets.append({"request": t, **r})
            target_cols.append(r["column_index"])

        x, y = build_windows(vmat, input_cols, target_cols)
        split = split_xy(x, y)

        for name in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]:
            np.save(case_dir / f"{name}.npy", split[name])

        shapes = {k: split[k].shape for k in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]}
        write_yaml_config(case_dir / "config.yaml", case, resolved_sensors, resolved_targets, shapes, split["counts"])

        summary[case["case_name"]] = {
            "resolved_sensors": resolved_sensors,
            "resolved_targets": resolved_targets,
            "counts": split["counts"],
            "shapes": {k: list(v) for k, v in shapes.items()},
        }

        print(f"[{case['case_name']}] done")
        print(f"  sensors: {[r['column_name'] for r in resolved_sensors]}")
        print(f"  targets: {[r['column_name'] for r in resolved_targets]}")
        print(f"  counts: {split['counts']}")

    (PROCESSED / "build_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
