"""Verify saved samples and print a Markdown table for the frozen shape rule."""

import hashlib
import json
from statistics import geometric_mean, median

from once import (
    ADDITIONAL,
    ADDITIONAL_M,
    ALL_M,
    CANDIDATE,
    PROTOCOL_WEIGHTS,
    RESULTS,
    compare,
)


def ranking(keys):
    """Rank by the slowest observed ratio across all M, without frequency weights."""
    data = [json.loads((RESULTS / f"{key}-nested.json").read_text()) for key in keys]
    return sorted(
        (
            (
                min(
                    row["us"]["03"] / row["us"][v]
                    for result in data
                    for row in result["cases"].values()
                ),
                v,
            )
            for v in data[0]["layouts"]
        ),
        reverse=True,
    )


def table(keys, sizes):
    records = {
        key: json.loads((RESULTS / f"{key}-test.json").read_text()) for key in keys
    }
    digest = hashlib.sha256(CANDIDATE.read_bytes()).hexdigest()
    ratios = []
    wins = 0
    print(
        "| M | "
        + " | ".join(f"[{k}](../results/once/{k}-test.json)" for k in keys)
        + " |"
    )
    print("| ---: |" + " ---: |" * len(keys))
    for m in sizes:
        values = []
        for result in records.values():
            assert result["candidate_sha256"] == digest
            assert result["tests"] == len(keys) * len(sizes)
            row = result["cases"][str(m)]
            samples = row["samples_us"]
            assert len(samples) == 3
            for name, t in row["us"].items():
                assert all(len(s[name]) == 11 for s in samples)
                assert t == median(v for s in samples for v in s[name])
            paired = compare(samples, "03", "adaptive", result["tests"])
            assert paired == row["comparison"]
            ratio = paired["paired_median"]
            ratios.append(ratio)
            wins += paired["win"]
            value = f"{ratio:.3f}×"
            values.append(f"**{value}**" if paired["win"] else value)
        print(f"| {m} | " + " | ".join(values) + " |")
    print(
        f"\n{wins} of {len(ratios)} cleared the win rule. {sum(r > 1 for r in ratios)} had a lower median paired latency. The geometric mean speedup was {geometric_mean(ratios):.3f}×.\n"
    )


if __name__ == "__main__":
    print("# Adaptive repack measurements\n")
    print(
        "The cells give the median paired time of lesson 03 divided by the adaptive time. Bold values pass the [win rule](README.md#benchmark). Each column links to the raw timings in microseconds.\n"
    )
    print("## Lesson cases\n")
    table(PROTOCOL_WEIGHTS, ALL_M)
    print("## Additional shapes\n")
    table(ADDITIONAL, ADDITIONAL_M)
    print("## Initial panel selection\n")
    print(
        "The offline screen ranks each pack by its lowest speedup over lesson 03 across the primary M values for that shape family. The screen uses ratios of median times. The later eight-row screen improved the N > K choice. The tables above use fresh samples from the final rule.\n"
    )
    print("| Shape family | Highest minimum | Runner-up |\n| --- | --- | --- |")
    for name, keys in (("N ≤ K", ["out"]), ("N > K", ["qkv", "qkvz"])):
        print(
            f"| {name} | "
            + " | ".join(f"`{v}` at {r:.3f}×" for r, v in ranking(keys)[:2])
            + " |"
        )
