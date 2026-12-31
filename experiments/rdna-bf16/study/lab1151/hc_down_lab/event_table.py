"""Audit event-only rotations and compare logical rates to APU calibration."""

import argparse
import csv
from itertools import permutations
from math import isclose
from statistics import mean, median

from ceilings import reference
from hc_gated.dot_lab import subwave_report

from .grid import ROOT, read, records
from .report import family, load


def calibrated():
    with (ROOT.parents[1] / "ceilings.csv").open() as f:
        (r,) = [
            t
            for t in csv.DictReader(f)
            if t["arch"] == "gfx1151" and t["device"] == "0"
        ]
    return {key: float(r[key]) for key in ("read_gbs", "wmma_tflops")}


def rates(stats, m, up, micros):
    n, k = (8192, 256) if up else (272, 8192)
    rank = 2 * m * k
    weight = 2 * n * k
    other = 2 * m * 8192 if up else 0
    writing = 2 * m * (2048 if up else 272)
    logical = weight + rank + other
    flops = 2 * m * n * k
    bandwidth = logical / 1000 / stats["read_gbs"]
    compute = flops / 1e6 / stats["wmma_tflops"]
    lower = max(bandwidth, compute)
    if not up:
        matrix = {"m": m, "n": n, "k": k, "active_us": micros}
        check = reference(matrix, stats)
        assert check["reference_pct"] == round(100 * lower / micros, 3)
    return {
        "weight_gbs": round(weight / 1000 / micros, 3),
        "useful_gbs": round((logical + writing) / 1000 / micros, 3),
        "gemm_tflops": round(flops / 1e6 / micros, 3),
        "input_us": round(bandwidth, 4),
        "wmma_us": round(compute, 4),
        "ideal_limit": "read" if bandwidth >= compute else "WMMA",
        "ideal_pct": round(100 * lower / micros, 3),
    }


def rotations(tag, stats):
    up = tag == "gpu_up"
    fit = tag == "fit_match"
    if fit:
        left, right = [read(tag + "_" + part) for part in ("a", "b")]
        assert left["source"] == right["source"] and left["seed"] != right["seed"]
        assert left["reader"] == right["reader"] == "j1w16"
        a, b = left["cases"], right["cases"]
        path = ROOT / (tag + "_summary.csv")
    elif up:
        a, b = [subwave_report.load(tag + "_" + part, True) for part in ("a", "b")]
        path = subwave_report.ROOT / (tag + "_summary.csv")
    else:
        a, b = [load(tag + "_" + part) for part in ("a", "b")]
        path = ROOT / (tag + "_held.csv")
    with path.open() as f:
        summary = {
            int(r["m"]): r for r in csv.DictReader(f) if not up or r["mode"] == "rotate"
        }
    assert set(a) == set(b)
    for k in sorted(a, key=lambda s: int(s.split("/")[1])):
        m = int(k.split("/")[1])
        p, q = a[k], b[k]
        assert p["clock"] == q["clock"] == "hip_event"
        assert all(
            len(r["orders"]) == 24
            and set(map(tuple, r["orders"])) == set(permutations(range(4)))
            for r in (p, q)
        )
        if up and k.endswith("/256"):
            continue
        if not fit:
            assert p["copies"] == q["copies"] == 80
            assert p["source"] == q["source"] and p["seed"] != q["seed"]
        assert set(p["times"]) == set(q["times"]) == {"rotate"}
        if up:
            names = [subwave_report.display(s) for s in p["paths"]]
        elif fit:
            names = ["j1w16", "j1w16", "stock", family(p["spec"])]
        else:
            names = [family(s) for s in p["specs"]]
        row = summary[m]
        ok = "calibration" if fit else row["pass_both" if up else "passed"]
        for side, slots in (
            ("worker", (3,)),
            ("stock", (2 if fit else 0,)),
            ("read" if fit else "current", (0, 1) if fit else (1, 2)),
        ):
            duration = mean(
                median(record["times"]["rotate"][i]) for record in (p, q) for i in slots
            )
            assert isclose(duration, float(row[side + "_us"]), abs_tol=1e-6)
            if side == "read":
                continue
            yield {
                "tag": tag,
                "direction": "up" if up else "down",
                "m": m,
                "role": side,
                "method": names[slots[0]],
                "trial_pass": ok,
                "hip_us": round(duration, 6),
                **rates(stats, m, up, duration),
                "reader_pct": row["matched_pct"] if fit and side == "worker" else "",
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+")
    p.add_argument("--out", default="event_rates")
    args = p.parse_args()
    stats = calibrated()
    rows = [r for t in args.tags for r in rotations(t, stats)]
    records(args.out, rows)
    for r in rows:
        if r["role"] == "worker":
            print(
                r["tag"],
                r["m"],
                r["method"],
                r["hip_us"],
                r["ideal_limit"],
                r["ideal_pct"],
                r["trial_pass"],
            )
