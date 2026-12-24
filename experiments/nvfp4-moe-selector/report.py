"""Compute a useful-work roof using the original Radeon 8060S calibration."""

import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
CAL = HERE.parent / "nvfp4-moe-roofline/results/measurements.json.gz"


def analyze(case, bandwidth, dense, pair):
    h, i, e, k = case["shape"]
    m, schedule = case["m"], case["schedule"]
    sizes = [n for n in case["counts"] if n]
    r = m * k
    u = len(sizes)
    assert len(case["counts"]) == e and sum(sizes) == r and max(sizes) <= m
    times = sorted(case["us"])
    assert times and all(math.isfinite(t) and t > 0 for t in times)
    us = median(times)
    layout = case.get("layout", {})

    def padded(height):
        return sum(math.ceil(n / height) * height for n in sizes)

    # Gate/up costs twice as many operations as down. Count only live rows
    # for the roof and include masked rows separately in the fill metric.
    dot_rows = 0
    gate_tile = 0
    if schedule in ("DIRECT", "STRIPS"):
        gate = down = r
        dot_rows = 3 * r
    elif schedule == "BATCHED":
        gate, down = padded(4), padded(16)
        dot_rows = 2 * r
    elif schedule == "MIXED":
        gate_tile = layout.get("rows", 0)
        light = [n for n in sizes if n <= 4]
        down = padded(16)
        gate = down - 12 * len(light)
        dot_rows = 2 * sum(light)
    elif schedule == "MEDIUM":
        gate_tile = 48
        gate = down = padded(16)
    else:
        assert schedule == "LONG"
        gate_tile = layout.get("gate_rows", 128 if r <= 128 * e else 96)
        band = {48: 16, 64: 32, 96: 48, 128: 32, 192: 48}[gate_tile]
        gate = padded(band)
        if layout.get("wave_tail"):
            for n in sizes:
                tail = n % gate_tile
                if 0 < tail <= 48:
                    gate += 16 * math.ceil(tail / 16) - band * math.ceil(tail / band)
        down = padded(32)

    flops = 6 * h * i * r
    dot = 2 * h * i * dot_rows
    payload = 3 * h * i * u * 9 // 16 + 4 * m * h + 8 * r + 8 * u
    memory = payload / (1000 * bandwidth)
    compute = (dot / pair + (flops - dot) / dense) / 1e6
    roof = max(memory, compute)
    return {
        "model": case["model"],
        "m": m,
        "hidden": h,
        "intermediate": i,
        "experts": e,
        "top_k": k,
        "schedule": schedule,
        "gate_tile": gate_tile or "",
        "active": u,
        "routes_per_active": r / u,
        "max_routes": max(sizes),
        "p10_us": times[round(0.1 * (len(times) - 1))],
        "median_us": us,
        "p90_us": times[round(0.9 * (len(times) - 1))],
        "useful_tflops": flops / us / 1e6,
        "ideal_bytes": payload,
        "flop_per_byte": flops / payload,
        "payload_gbps": payload / us / 1e3,
        "memory_us": memory,
        "compute_us": compute,
        "roof_us": roof,
        "roof_tflops": flops / roof / 1e6,
        "roof_pct": 100 * roof / us,
        "ideal_limit": "compute" if compute > memory else "memory",
        "math_fill_pct": 300 * r / (2 * gate + down),
    }


def calibration(meta):
    with gzip.open(CAL) as f:
        data = json.load(f)
    cal = data["calibration"]
    assert cal["device"] == data["dot"]["device"] == {k: meta[k] for k in cal["device"]}
    limits = (
        max(x["gbps"] for x in cal["read"]),
        max(x["tflops"] for x in cal["compute"]),
        max(x["tflops"] for x in data["dot"]["dot"]),
    )
    return limits


def main():
    meta, *cases = map(json.loads, (HERE / "samples.jsonl").read_text().splitlines())
    assert all(len(c["us"]) == 21 for c in cases)
    limits = calibration(meta)
    rows = [analyze(c, *limits) for c in cases]
    models = list(dict.fromkeys(row["model"] for row in rows))
    assert len(models) == 5
    assert [(r["model"], r["m"]) for r in rows] == [
        (model, 2**n) for model in models for n in range(14)
    ]
    with (HERE / "baseline.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
            )
    for model in models:
        subset = [r for r in rows if r["model"] == model]
        print(model, [round(r["roof_pct"], 1) for r in subset])
    return rows


if __name__ == "__main__":
    main()
