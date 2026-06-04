#!/usr/bin/env python3
import csv
import json
import re
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"
META = ROOT / "datasets" / "interim" / "metadata"

BUS_FILES = [RAW / "Bus_A.csv", RAW / "Bus_B.csv", RAW / "Bus_C.csv"]
SIGNAL_FILES = [
    RAW / "VLine_A_with_header.csv",
    RAW / "VLine_C_with_header.csv",
    RAW / "QLine_A_with_header.csv",
    RAW / "QLine_C_with_header.csv",
    RAW / "PLine_C_with_header.csv",
]

def read_header(path: Path):
    with path.open("r", newline="") as f:
        return next(csv.reader(f))

def phase_from_node(node_id: str) -> str:
    m = re.search(r"\.(\d(?:\.\d)*)$", node_id)
    if not m:
        return ""
    code = m.group(1)
    mapping = {"1": "A", "2": "B", "3": "C", "0": "N"}
    parts = [mapping.get(p, p) for p in code.split(".")]
    parts = [p for p in parts if p != "N"]
    if not parts:
        return ""
    uniq = []
    for p in parts:
        if p not in uniq:
            uniq.append(p)
    return "/".join(uniq)

def base_bus_from_node(node_id: str) -> str:
    # sx49a1.1.2 -> 49
    m = re.match(r"^sx(\d+)", node_id)
    if m:
        return m.group(1)
    # x49a.1.0 -> 49
    m = re.match(r"^x(\d+)", node_id)
    if m:
        return m.group(1)
    # 49.1.2.3, 150r.1, 300_open
    m = re.match(r"^(\d+)", node_id)
    if m:
        return m.group(1)
    return ""

def node_type_from_node(node_id: str) -> str:
    if node_id.startswith("sx"):
        return "secondary_customer"
    if node_id.startswith("x"):
        return "secondary_transformer"
    if re.match(r"^\d+r(?:\.|$)", node_id):
        return "regulator"
    if "open" in node_id:
        return "switch"
    if re.match(r"^\d+(?:\.|$)", node_id):
        return "primary"
    return "other"

def appears_in_map(node_id: str) -> str:
    return "false" if (node_id.startswith("x") or node_id.startswith("sx")) else "true"

def merge_phase(old: str, new: str) -> str:
    if not old:
        return new
    if not new:
        return old
    s = []
    for p in (old + "/" + new).split("/"):
        if p and p not in s:
            s.append(p)
    return "/".join(s)

def build_node_table():
    rows = OrderedDict()
    for path in BUS_FILES:
        header = read_header(path)
        for node_id in header:
            node_id = node_id.strip()
            if not node_id:
                continue
            phase = phase_from_node(node_id)
            row = {
                "node_id": node_id,
                "base_bus": base_bus_from_node(node_id),
                "phase": phase,
                "node_type": node_type_from_node(node_id),
                "appears_in_map": appears_in_map(node_id),
            }
            if node_id in rows:
                rows[node_id]["phase"] = merge_phase(rows[node_id]["phase"], phase)
            else:
                rows[node_id] = row

    out = META / "node_table.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["node_id", "base_bus", "phase", "node_type", "appears_in_map"])
        w.writeheader()
        w.writerows(rows.values())
    return len(rows)

def build_signal_table():
    out_rows = []
    for path in SIGNAL_FILES:
        header = read_header(path)
        m = re.match(r"^([VPQ])Line_([ABC])_with_header\.csv$", path.name)
        if not m:
            continue
        feature, phase = m.group(1), m.group(2)
        for i, col in enumerate(header, start=1):
            col = col.strip()
            if not col:
                continue
            out_rows.append({
                "signal_id": f"{feature}_{phase}__{col}",
                "source_file": path.name,
                "feature": feature,
                "phase": phase,
                "column_name": col,
                "column_index": i,
            })

    out = META / "signal_table.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["signal_id", "source_file", "feature", "phase", "column_name", "column_index"])
        w.writeheader()
        w.writerows(out_rows)
    return len(out_rows)

def update_manifest(node_count: int, signal_count: int):
    path = META / "data_manifest.json"
    data = {}
    if path.exists():
        data = json.loads(path.read_text())

    data["updated_at_utc"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    data["metadata_stats"] = {
        "node_table_rows": node_count,
        "signal_table_rows": signal_count,
    }
    data.setdefault("notes", [])
    note = "node_table.csv and signal_table.csv auto-populated from Bus_* and *Line_*_with_header.csv"
    if note not in data["notes"]:
        data["notes"].append(note)

    path.write_text(json.dumps(data, indent=2))

if __name__ == "__main__":
    META.mkdir(parents=True, exist_ok=True)
    node_count = build_node_table()
    signal_count = build_signal_table()
    update_manifest(node_count, signal_count)
    print(f"node_table rows: {node_count}")
    print(f"signal_table rows: {signal_count}")
