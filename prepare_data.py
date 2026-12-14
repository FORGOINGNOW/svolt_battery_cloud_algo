"""Fetch pinned public NASA MAT copies and extract discharge summaries locally."""

import csv, hashlib, io, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
BASE = "https://raw.githubusercontent.com/Wondermindimran/Battery_Energy_Storage_System_Performance_Analysis/76cf79b600eddb31bc0e42bb77ee42edb7d21f4b/data/raw/"
FILES = {
    "B0005": "8ecf6c78caf437a36fec60cf02470510b46e9162",
    "B0006": "8867cf00c30a521848d83b2d31be3e162710e7ad",
    "B0007": "d6289aa0c6b3126d98cfe7fdecfaec4a78d5eaad",
    "B0018": "13ef3ffda5be655edc2ed08a52073aedf73b548b",
}


def extract(cell):
    file = ROOT / "data" / f"{cell}.mat"
    if file.exists():
        raw = file.read_bytes()
    else:
        with urllib.request.urlopen(BASE + file.name, timeout=120) as res:
            raw = res.read()
    if (
        hashlib.sha1(f"blob {len(raw)}".encode() + bytes([0]) + raw).hexdigest()
        != FILES[cell]
    ):
        raise ValueError("Git blob mismatch " + cell)
    if not file.exists():
        file.write_bytes(raw)
    cycles = loadmat(io.BytesIO(raw), simplify_cells=True)[cell]["cycle"]
    rows = []
    for cycle in cycles:
        if cycle["type"] != "discharge":
            continue
        d = cycle["data"]
        q = float(d["Capacity"])
        if not 0 < q < 3:
            raise ValueError("unexpected capacity")
        rows.append(
            (
                cell,
                len(rows) + 1,
                q,
                float(np.max(d["Temperature_measured"])),
                float(cycle["ambient_temperature"]),
                float(d["Time"][-1]),
            )
        )
    print(cell, len(rows), rows[0], rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    folder = ROOT / "data"
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        groups = list(pool.map(extract, FILES))
    with (folder / "cycles.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["cell", "cycle", "capacity", "peak_temp", "ambient", "seconds"])
        for rows in groups:
            out.writerows(rows)
