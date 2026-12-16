"""Summarize KV-A candidate screens and independently captured repeat graphs."""

import gzip
import json
from collections import defaultdict
from statistics import geometric_mean, median

from catalog import HERE


def paired(after, before):
    assert len(after) == len(before) and min(after + before) > 0
    return median(x / y for x, y in zip(after, before, strict=True))


def trials(screen):
    clean = {r["i"] for r in screen["isa"] if r["ok"]}
    controls = {}
    for row in screen["rows"]:
        device = row["gpu"]
        if row["opt"] == 0:
            controls[device] = row
            continue
        base = controls[device]
        for key in ("m", "seed", "rotation"):
            assert row[key] == base[key]
        if screen["isa"]:
            assert row["opt"] in clean
        assert len(row["times"]) == 9
        yield row["m"], row["opt"], paired(row["times"], base["times"])


def summary(values):
    return (
        f"{sum(t < 1 for t in values)}/{len(values)} | "
        f"{geometric_mean(values) - 1:+.2%} | {max(values) - 1:+.2%}"
    )


def main():
    with gzip.open(HERE / "gfx1201-vllm-kva-search.json.gz") as f:
        data = json.load(f)
    lines = [
        "# KV-A selector trials",
        "",
        "[Layer results](kva.md) · [Graph timings and candidate settings](gfx1201-vllm-kva-search.json.gz)",
        "",
        "## Candidate selection",
        "",
        "The control precedes each group of candidates in the archive. Each trial compares the median of nine paired latency ratios. Each table reports the geometric mean and the largest latency change. Negative percentages mean faster execution.",
        "",
        "| Screen | Builds with scratch or spills | Faster comparisons | Mean change | Worst change |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key in (
        "a13",
        "t13",
        "e13",
        "s13",
        "mem13",
        "k13",
        "r13",
        "p13",
        "p41",
        "d13",
        "d41",
        "w13",
        "w41",
    ):
        tests = data[key]
        isa = tests["isa"]
        bad = f"{sum(not r['ok'] for r in isa)}/{len(isa)}" if isa else "Unmeasured"
        values = [t for _, _, t in trials(tests)]
        lines.append(f"| {key} | {bad} | {summary(values)} |")
    lines += [
        "",
        "The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) describes the screens. The p13 and p41 sweeps each tested 162 sizes. The later d and w screens compare against the chosen selector. The following table includes only the 129 sizes where dispatch changes. Each run used 24 weights.",
        "",
        "| FlyDSL | M | Option | Faster sizes | Mean change | Worst change |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    versions = (("0.4.1", "41"), ("0.5.5", "13"))
    ranges = (
        (129, 608, 300),
        (609, 960, 346),
        (961, 1024, 342),
        (1025, 1088, 346),
        (1281, 1536, 346),
    )
    for version, tag in versions:
        points = list(trials(data["p" + tag]))
        assert len({m for m, _, _ in points}) == 162
        for low, high, opt in ranges:
            ratios = [t for m, v, t in points if low <= m <= high and v == opt]
            lines.append(f"| {version} | {low}–{high} | {opt} | {summary(ratios)} |")
    lines += [
        "",
        "## Independent repeats",
        "",
        "Both R9700s replayed each size with the current graph captured first and last. Each trial rotated 58 weights for 13 measured rounds after three warmups. Columns show the median paired latency change for each device and capture order. The last column is the median of all four trials.",
    ]
    for version, tag in versions:
        repeats = defaultdict(dict)
        for r in data["balanced" + tag]:
            opt = next(o for a, b, o in ranges if a <= r["m"] <= b)
            assert data["p" + tag]["choices"][str(opt)] == r["config"]
            assert len(r["after_layer"]) == 13
            assert r["rotation"] == 58 and max(r["relative_l2"]) < 0.005
            repeats[r["m"]][r["gpu"], r["reverse"]] = paired(
                r["after_layer"], r["previous_layer"]
            )
        assert len(repeats) == 50
        lines += [
            "",
            f"### FlyDSL {version}",
            "",
            "| M | GPU 0, previous first | GPU 0, current first | GPU 1, previous first | GPU 1, current first | Median |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m, group in sorted(repeats.items()):
            assert len(group) == 4
            cells = [group[g, r] for g in (0, 1) for r in (False, True)]
            row = " | ".join(f"{t - 1:+.2%}" for t in (*cells, median(cells)))
            lines.append(f"| {m} | {row} |")
    (HERE / "kva-trials.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
