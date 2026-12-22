"""Recompute recorded BF16 MoE graph comparisons and verify the lesson sources.

Run with Python 3.10+ and the standard library. The check reads the original
samples and source files. It needs no GPU.
"""

import csv
import hashlib
import json
import math
from itertools import pairwise
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
MOE = ROOT / "lessons/01-gpu-programming/15-bf16-moe"
EXPERIMENTS = ROOT / "experiments/bf16-expert-ownership"
SHORT = MOE / "expert-ownership/results"
LONG = MOE / "prefil/results"


def require(condition, context):
    if not condition:
        raise ValueError(context)


def compare(previous, current):
    wins = sum(y < x for x, y in zip(previous, current, strict=True))
    old, new = median(previous), median(current)
    return wins, round(old / new, 4), new < old and 2 * wins > len(current)


def check_report(path, sources, *, progression):
    report = json.loads(path.read_text())
    if "source_sha256" not in report:
        # The per-slot numerical diagnostic contains no timing data.
        require("cases" not in report, path)
        return 0
    hashes = report["source_sha256"]
    if isinstance(hashes, str):
        hashes = {Path(report["source"]).parent.name: hashes}
    for name, digest in hashes.items():
        require(sources[name] == digest, f"{path} differs from {name}/solution.py")
    options = report["options"]
    require(list(report["cases"]) == options["cases"], path)
    if options.get("profile"):
        return 0
    count = 0
    for label, case in report["cases"].items():
        context = f"{path} {label}"
        g = case["graph"]
        samples = g["samples_us"]
        require(
            set(samples) == set(case["max_abs_error"]) == set(g["median_us"]), context
        )
        for name, values in samples.items():
            require(
                len(values) == options["rounds"]
                and all(math.isfinite(v) and v > 0 for v in values),
                context,
            )
            require(median(values) == g["median_us"][name], f"{context} {name}")
        require(g["comparisons"], context)
        for pair in g["comparisons"]:
            previous = samples[pair["baseline"]]
            current = samples[pair["candidate"]]
            require(
                compare(previous, current)
                == (pair["wins"], pair["speedup"], pair["passed"]),
                f"{context} {pair}",
            )
            if progression:
                require(pair["passed"], f"{context} failed the promotion test")
            count += 1
    return count


def check_course(path):
    by_case = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            series = [float(row[f"us_{i}"]) for i in range(1, 10)]
            require(median(series) == float(row["median_us"]), (path, row["lesson"]))
            case = row["tokens"], row["routing"]
            by_case.setdefault(case, []).append((row["lesson"], series))
    require(len(by_case) == 4, path)
    for case, runs in by_case.items():
        require(
            [name[:2] for name, _ in runs] == [f"{i:02d}" for i in range(8)],
            (path, case),
        )
        for (_, old), (name, new) in pairwise(runs):
            require(compare(old, new)[2], (path, case, name))
    return sum(len(runs) - 1 for runs in by_case.values())


def check_screening():
    count = 0
    with (EXPERIMENTS / "screening.csv").open() as f:
        for row in csv.DictReader(f):
            series = list(map(float, row["samples_us"].split()))
            require(
                len(series) == int(row["rounds"])
                and median(series) == float(row["median_us"]),
                (row["sweep"], row["case"], row["variant"]),
            )
            count += 1
    return count


def main():
    sources = {
        p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in (MOE, EXPERIMENTS)
        for p in directory.rglob("solution.py")
    }
    retained = sum(
        check_report(p, sources, progression=True)
        for folder in (SHORT, LONG)
        for p in folder.glob("*.json")
    )
    retained += sum(
        check_course(SHORT / name) for name in ("gfx1151.csv", "gfx1151-confirm.csv")
    )
    experimental = sum(
        check_report(p, sources, progression=False) for p in EXPERIMENTS.rglob("*.json")
    )
    print(f"Confirmed {retained} passing comparisons in the lesson reports.")
    print(
        f"Recomputed {experimental} experimental comparisons and {check_screening()} screening medians."
    )


if __name__ == "__main__":
    main()
