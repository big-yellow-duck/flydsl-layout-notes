"""Rank gfx1151 rotation gaps at each M, using held local calibration rates.

Useful bytes count each BF16 input, weight and output once. These are proxies,
not hardware counters. The gap is per projection stack, not a model speedup.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

from real_roles import roles

RUNS = Path(__file__).resolve().parent / "runs"


def measure(row, bandwidth, compute):
    n, k, pitch, layers = roles[row["id"]]
    m = row["m"]
    assert row["key"] == f"gfx1151/{m}/{n}/{k}/{pitch}"
    assert row["layers"] == layers and row["mode"] == "graph"
    assert row["clock"] == "hip_event_per_replay"
    assert 0 <= row["rel_l2_stock"] < 0.006 and 0 <= row["rel_l2_fp32"] < 0.003
    assert len(row["order"]) == row["rounds"] >= 12
    assert all(sorted(p) == [0, 1, 2] for p in row["order"])
    for samples in row["times"]:
        assert len(samples) == row["rounds"]
        assert all(math.isfinite(t) and t > 0 for t in samples)
    a, b, candidate = map(median, row["times"])
    assert (a, b, candidate) == (
        row["stock_us"],
        row["duplicate_us"],
        row["candidate_us"],
    )
    us = candidate if row["passed"] else min(a, b)
    useful = 2 * (m * k + k * n + m * n)
    flops = 2 * m * n * k
    read_us = useful / (bandwidth * 1e3)
    math_us = flops / (compute * 1e6)
    target = max(read_us, math_us)
    return {
        "key": row["key"],
        "m": m,
        "layers": layers,
        "actual_first": row["actual_first_input"],
        "kernel": row["spec"]["kernel"] if row["passed"] else "stock",
        "bound": "read" if read_us >= math_us else "compute",
        "us": us,
        "reference_us": target,
        "useful_GBs": useful / (us * 1e3),
        "TFLOPs": flops / (us * 1e6),
        "pct": 100 * target / us,
        "gap_ms": (us - target) * layers / 1000,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path, nargs="?", default=RUNS / "qevents.jsonl")
    args = parser.parse_args()
    roof = json.loads((RUNS / "dec31_pairs/roofline.json").read_text())
    with args.events.open() as f:
        rows = [
            measure(json.loads(line), roof["read"]["run1"], roof["square"]["run1"])
            for line in f
        ]
    assert rows and len({r["key"] for r in rows}) == len(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    writer.writeheader()
    for row in sorted(rows, key=lambda r: (r["m"], -r["gap_ms"])):
        writer.writerow(
            {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
        )


if __name__ == "__main__":
    main()
