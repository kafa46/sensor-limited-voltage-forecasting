#!/usr/bin/env python3
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"
INTERIM = ROOT / "datasets" / "interim"
MATRICES = INTERIM / "matrices"
META_MANIFEST = INTERIM / "metadata" / "data_manifest.json"

TARGETS = [
    ("VLine_A.csv", "V_A.npy"),
    ("QLine_A.csv", "Q_A.npy"),
    ("VLine_C.csv", "V_C.npy"),
    ("QLine_C.csv", "Q_C.npy"),
    ("PLine_C.csv", "P_C.npy"),
]


def count_rows_cols(csv_path: Path):
    with csv_path.open("r", newline="") as f:
        reader = csv.reader(f)
        first = next(reader)
        n_cols = len(first)
        n_rows = 1 + sum(1 for _ in reader)
    return n_rows, n_cols


def load_csv_to_array(csv_path: Path, n_rows: int, n_cols: int):
    arr = np.empty((n_rows, n_cols), dtype=np.float32)
    with csv_path.open("r", newline="") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if len(row) != n_cols:
                raise ValueError(f"Column mismatch in {csv_path} at row {i}: expected {n_cols}, got {len(row)}")
            arr[i, :] = np.asarray(row, dtype=np.float32)
    return arr


def update_manifest(stats):
    data = {}
    if META_MANIFEST.exists():
        data = json.loads(META_MANIFEST.read_text())

    data["updated_at_utc"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    data["matrix_stats"] = stats

    data.setdefault("notes", [])
    note = "interim matrices (*.npy) generated from raw *Line_*.csv (no-header numeric files)"
    if note not in data["notes"]:
        data["notes"].append(note)

    META_MANIFEST.write_text(json.dumps(data, indent=2))


def main():
    MATRICES.mkdir(parents=True, exist_ok=True)
    stats = {}

    for src_name, out_name in TARGETS:
        src = RAW / src_name
        out = MATRICES / out_name

        n_rows, n_cols = count_rows_cols(src)
        arr = load_csv_to_array(src, n_rows, n_cols)
        np.save(out, arr)

        stats[out_name] = {
            "source": str(src.relative_to(ROOT)),
            "shape": [int(arr.shape[0]), int(arr.shape[1])],
            "dtype": str(arr.dtype),
        }
        print(f"saved {out_name}: shape={arr.shape}, dtype={arr.dtype}")

    update_manifest(stats)


if __name__ == "__main__":
    main()
