"""Summarize paired fused timings and read volumes from the saved runs."""

import json
from statistics import geometric_mean, median

from panel_sweep import CASES, RESULTS, SIZES
from standalone import compare

PAIRS = (
    ("control", "rule"),
    ("control", "32x512"),
    ("32x128", "32x512"),
    ("32x128", "32x64"),
)


def timings():
    records = {key: json.loads((RESULTS / f"{key}.json").read_text()) for key in CASES}
    tests = 2 * len(PAIRS) * len(CASES) * len(SIZES)
    for a, b in PAIRS:
        ratios = []
        wins = []
        losses = []
        for key, record in records.items():
            labels = {
                "control": "rows" if "rows" in record["layouts"] else "aligned",
                "rule": record["selected"],
            }
            x, y = labels.get(a, a), labels.get(b, b)
            for m, row in record["cases"].items():
                if x not in row["us"] or y not in row["us"]:
                    continue
                samples = row["samples_us"]
                result = compare(samples, x, y, tests)
                ratios.append(result["paired_median"])
                if result["win"]:
                    wins.append(f"{key}/{m}")
                if compare(samples, y, x, tests)["win"]:
                    losses.append(f"{key}/{m}")
        print(
            f"{a}/{b} over {len(ratios)} cases, geometric mean {geometric_mean(ratios):.3f}x"
        )
        print(b, "wins", wins, "losses", losses)


def read_mib(samples, prefix, sizes):
    counts = [samples[f"{prefix}{size}B_sum"] for size in sizes]
    totals = [
        sum(size * n for size, n in zip(sizes, values, strict=True))
        for values in zip(*counts, strict=True)
    ]
    return median(totals) / 2**20


def counters():
    print("source M panel stage_K GL1_to_GL2_MiB GL2_external_MiB")
    for row in json.loads((RESULTS / "counters.json").read_text()):
        gl1 = read_mib(row["samples"], "GL1C_GL2_REQ_READ_", (32, 64, 128))
        gl2 = read_mib(row["samples"], "GL2C_EA_RDREQ_", (32, 64, 96, 128))
        print(
            row["source"],
            row["m"],
            row["layout"],
            row["stage"],
            round(gl1, 2),
            round(gl2, 2),
        )


if __name__ == "__main__":
    timings()
    counters()
