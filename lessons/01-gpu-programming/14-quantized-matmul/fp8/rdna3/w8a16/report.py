"""Recompute lesson comparisons from saved graph timings and emit Markdown."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from benchmark import PROTOCOL_WEIGHTS, ROOT, SEEDS, paired_test
from fixtures import PROJECTIONS


def comparisons(row):
    return {
        "01/02": row["comparisons"]["01/02"],
        "02/03": row["comparisons"]["02/03"],
        "separate/03": row["separate_over_fused"],
        "resident/03": row["resident_over_fused"],
    }


def validate(report):
    """Reject incomplete samples, stale source hashes and inconclusive lesson steps."""
    hashes = {
        p.parent.name[:2]: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(ROOT.glob("[0-9][0-9]-*/solution.py"))
    }
    if report["kernels"] != hashes or list(hashes) != ["01", "02", "03"]:
        raise ValueError("expected the three current solutions in order")
    if (
        report["separate"]
        and report["separate"]
        != hashlib.sha256((ROOT / "separate.py").read_bytes()).hexdigest()
    ):
        raise ValueError("different separate-decode implementation")
    seen = set()
    count = 0
    for row in report["cases"]:
        key = row["projection"], row["m"]
        _, _, parts, k = PROJECTIONS[key[0]]
        if key in seen or row["k"] != k or row["n"] != sum(n for _, n in parts):
            raise ValueError(f"duplicate or invalid shape {key}")
        seen.add(key)
        times = row["median_us"]
        rounds = row["rounds"]
        if [batch["seed"] for batch in rounds] != list(SEEDS):
            raise ValueError(f"unexpected seeds for {key}")
        for batch in rounds:
            if len(batch["orders"]) != report["rounds_per_seed"] or any(
                sorted(order) != sorted(times) for order in batch["orders"]
            ):
                raise ValueError(f"incomplete measurement order for {key}")
            for name in times:
                values = batch["us"][name]
                if len(values) != len(batch["orders"]) or any(
                    not math.isfinite(x) or x <= 0 for x in values
                ):
                    raise ValueError(f"invalid timing for {key} {name}")
                if not math.isfinite(batch["max_abs_fp32_error"][name]):
                    raise ValueError(f"nonfinite error for {key} {name}")
        for name, us in times.items():
            if median(x for batch in rounds for x in batch["us"][name]) != us:
                raise ValueError(f"wrong median for {key} {name}")
        for name, saved in comparisons(row).items():
            left, right = name.split("/")
            if left not in times and saved is None:
                continue
            count += 1
            ratios = [
                [
                    a / b
                    for a, b in zip(batch["us"][left], batch["us"][right], strict=True)
                ]
                for batch in rounds
            ]
            actual = paired_test(ratios, report["tests"])
            if saved != actual:
                raise ValueError(f"wrong paired statistics for {key} {name}")
            if name in row["comparisons"] and not actual["win"]:
                raise ValueError(f"failed promotion for {key} {name}")
    if not seen or count != report["tests"]:
        raise ValueError("incomplete comparison family")
    return seen


def show(report):
    print(f"# FP8 W8A16 timings on {report['arch']}\n")
    print(
        "Times are median microseconds per projection. Throughput counts 2 × M × N × K operations for lesson 03.\n"
    )
    print("## Forward time\n")
    print(
        "| Weight | M | Schedule × group | 01 | 02 | 03 | Separate | Resident | TFLOP/s |"
    )
    print("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in report["cases"]:
        route, group = row["schedules"]["03"]
        us = row["median_us"]
        tflops = 2 * row["m"] * row["n"] * row["k"] / us["03"] / 1e6
        times = " | ".join(
            f"{us[key]:,.1f}" if key in us else "—"
            for key in ["01", "02", "03", "separate", "resident"]
        )
        print(
            f"| {row['projection']} | {row['m']} | {route} × {group} | {times} | {tflops:.2f} |"
        )
    print("\n## Paired speedups\n")
    print(
        "Divide the first time by the second within each round. Larger values favor the later lesson. Each lesson cell shows the paired median followed by the lower order statistic in parentheses. Bold control ratios pass the same win rule. A dash means the control was omitted.\n"
    )
    print("| Weight | M | 01 / 02 | 02 / 03 | Separate / 03 | Resident / 03 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for row in report["cases"]:
        entries = []
        for name, stat in comparisons(row).items():
            if not stat:
                entries.append("—")
                continue
            ratio = f"{stat['paired_median']:.2f}×"
            if name in row["comparisons"]:
                ratio += f" ({stat['lower']:.2f}×)"
            elif stat["win"]:
                ratio = f"**{ratio}**"
            entries.append(ratio)
        print(f"| {row['projection']} | {row['m']} | {' | '.join(entries)} |")
    print("\n[Method and interpretation](README.md)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--m",
        type=int,
        nargs="+",
        help="Require these row counts for all three projections",
    )
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    seen = validate(report)
    if args.m and seen != {(name, m) for name in PROTOCOL_WEIGHTS for m in args.m}:
        parser.error("cases differ from requested shape matrix")
    show(report)
