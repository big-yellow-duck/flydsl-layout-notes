"""Rank storage orders across M, keeping one physical layout per projection."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

HERE = Path(__file__).resolve().parent
RANGES = {
    "all": (1, 8192),
    "decode": (1, 16),
    "batch": (32, 128),
    "prefill": (256, 8192),
}
PLAIN = "row"


def collect(files):
    data = defaultdict(dict)
    for path in files:
        with path.open() as handle:
            _, *records = map(json.loads, handle)
        for record in records:
            model, m = record["model"], record["m"]
            for label, comp in record["paired"].items():
                if label.startswith("fresh-"):
                    continue
                slot = data[model, label]
                assert m not in slot, (model, label, m)
                slot[m] = comp
    return data


def describe(ms, by_m):
    saved = [by_m[m]["saved_pct"] for m in ms]
    return {
        "n": len(saved),
        "wins": sum(by_m[m]["both_halves"] for m in ms),
        "geometric_pct": 100 * (1 - geometric_mean(1 - r / 100 for r in saved)),
        "median_pct": median(saved),
        "worst_pct": min(saved),
        "best_pct": max(saved),
    }


def rank(data, model, side, ms):
    took = []
    for (name, label), by_m in data.items():
        stage, layout = label.split("-", 1)
        if name != model or side != stage or not set(ms) <= set(by_m):
            continue
        took.append({"layout": layout, **describe(ms, by_m)})
    return sorted(took, key=lambda info: info["geometric_pct"], reverse=True)


def shortlist(scores):
    """Include a uniform rule, best aggregate and least worst-case slowdown."""
    if not scores:
        return []
    most_wins = max(scores, key=lambda s: (s["wins"], s["geometric_pct"]))
    strongest_min = max(scores, key=lambda s: s["worst_pct"])
    return list(
        dict.fromkeys(
            [scores[0]["layout"], most_wins["layout"], strongest_min["layout"]]
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--ranges", nargs="+", choices=RANGES, default=list(RANGES))
    parser.add_argument("--min-m", type=int, default=1)
    parser.add_argument("--top", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = collect(args.files)
    result = {}
    for section in args.ranges:
        start, end = RANGES[section]
        ms = [2**p for p in range(14) if max(args.min_m, start) <= 2**p <= end]
        if not ms:
            continue
        result[section] = {}
        print(
            section, len(ms), "cases per model, geometric mean savings %, min %, wins"
        )
        for model in dict.fromkeys(m for m, _ in data):
            row = result[section][model] = {}
            report = []
            for side in ("gate", "down", "both"):
                ordered = rank(data, model, side, ms)
                if not ordered:
                    continue
                row[side] = ordered
                best = " ".join(
                    f"{r['layout']} {r['geometric_pct']:+.2f}/{r['worst_pct']:+.2f} {r['wins']}"
                    for r in ordered[: args.top]
                )
                report.append(side + " " + best)
            print(model, *report)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
