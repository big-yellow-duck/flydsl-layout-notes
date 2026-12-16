"""Summarize KV-A grid trials and paired checks on the full weight rotation."""

import gzip
import json
from collections import defaultdict
from statistics import geometric_mean, median

from catalog import HERE


def paired(after, before):
    assert len(after) == len(before) and min(after + before) > 0
    return median(x / y for x, y in zip(after, before, strict=True))


def trials(rows):
    controls = {}
    for r in rows:
        assert len(r["times"]) == 9
        gpu = r["gpu"]
        if not r["opt"]:
            controls[gpu] = r
            continue
        ref = controls[gpu]
        assert all(ref[k] == r[k] for k in ("seed", "rotation", "m", "n", "k"))
        assert sum(r["opt"]) == r["m"] and min(r["opt"]) > 0
        assert all(v % 128 == 0 for v in r["opt"][:-1])
        yield paired(r["times"], ref["times"])


def repeats(rows):
    by_m = defaultdict(list)
    for r in rows:
        assert r["rotation"] == 58 and len(r["after"]) == 11
        assert sum(r["rows"]) == sum(r["previous_rows"]) == r["m"]
        assert r["previous_rows"] != r["rows"]
        by_m[r["m"]].append(r)
    return dict(sorted(by_m.items()))


def summary(ratios):
    return (
        f"{sum(t < 1 for t in ratios)}/{len(ratios)} | "
        f"{geometric_mean(ratios) - 1:+.2%} | {max(ratios) - 1:+.2%}"
    )


def wide_table(archive):
    with gzip.open(HERE / "gfx1201-vllm-initial.json.gz") as f:
        devices = json.load(f)["devices"]
    data = defaultdict(dict)
    for version, run in archive.items():
        for row in run["wide"]:
            gpu = row["gpu"]
            device = devices[str(gpu)]
            bw = max(t["gbps"] for t in device["samples"])
            fp8 = next(
                float(t["tflops"]) for t in device["loops"] if t["mode"] == "both"
            )
            m, n, k = row["m"], row["n"], row["k"]
            assert m == 64 and n > 1024
            payload = n * k * 9 // 16 + 4 + 2 * m * (n + k)
            budget = max(payload / (bw * 1e3), 2 * m * n * k / (fp8 * 1e6)) / 0.85
            assert all(len(v) == 13 and min(v) > 0 for v in row["times"].values())
            times = {k: median(v) for k, v in row["times"].items()}
            data[n, k, bool(row["zeros"])][version, gpu] = (
                times["core"] / budget - 1,
                times["layer"] / budget - 1,
                times["layer"] - budget,
                times["convert"],
            )
    assert len(data) == 17
    for (n, k, clear), group in sorted(data.items()):
        assert len(group) == 4
        core, layer, gap, convert = zip(*group.values(), strict=True)
        yield (
            f"| {n} | {k} | {'Yes' if clear else 'No'} | {median(convert):.2f} | "
            f"{min(core):+.1%} to {max(core):+.1%} | {min(layer):+.1%} to {max(layer):+.1%} "
            f"| {median(gap):+.2f} |"
        )


def main():
    with gzip.open(HERE / "gfx1201-vllm-grid-search.json.gz") as f:
        archive = json.load(f)
    versions = sorted(archive)
    lines = [
        "# KV-A prefill grid trials",
        "",
        "[Layer results](grid.md) · [Graph samples](gfx1201-vllm-grid-search.json.gz)",
        "",
        "## Choosing the chunks",
        "",
        "The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) describes the candidate sets. Each comparison takes the median of nine paired HIP graph time ratios. The table reports geometric means. Negative values mean less time.",
        "",
        "| FlyDSL | Screen | Weights | Faster trials | Mean change | Worst change |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    count = 0
    for version in versions:
        for label, rows in archive[version]["screens"].items():
            values = list(trials(rows))
            (rotation,) = {r["rotation"] for r in rows}
            count += len(values)
            lines.append(f"| {version} | {label} | {rotation} | {summary(values)} |")
    assert count == 3910

    lines += [
        "",
        "## Full weight rotation",
        "",
        "Each trial used 58 weights, two alternating BF16 inputs, three warmups and 11 paired graph timings. Times cover the full layer. Negative percentages indicate lower latency. The size summary gives the median trial ratio at each M equal weight.",
        "",
        "At sizes with four trials, each card captured the two graphs in both orders. Other sizes have one trial on the listed GPU. Memory is peak additional allocation during one eager call in MiB, including the output. The launch count includes initial conversion and the last WMMA grid.",
    ]
    for version in versions:
        groups = repeats(archive[version]["repeats"])
        table = []
        values = []
        for m, group in groups.items():
            assert len(group) in (1, 4)
            assert len({(r["gpu"], r["reverse"]) for r in group}) == len(group)
            ratios = [paired(r["after"], r["previous"]) for r in group]
            values.append(median(ratios))
            (nodes,) = {
                (1 + len(r["previous_rows"]), 1 + len(r["rows"])) for r in group
            }
            mb = [median(r["peak_bytes"][j] for r in group) / 2**20 for j in (0, 1)]
            times = [median(median(r[k]) for r in group) for k in ("previous", "after")]
            gpu = "Both" if len(group) == 4 else str(group[0]["gpu"])
            table.append(
                f"| {m} | {gpu} | {nodes[0]} → {nodes[1]} | {mb[0]:.2f} → {mb[1]:.2f} "
                f"| {times[0]:.2f} | {times[1]:.2f} | {sum(r < 1 for r in ratios)}/{len(group)} "
                f"| {median(ratios) - 1:+.2%} | {max(ratios) - 1:+.2%} |"
            )
        lines += [
            "",
            f"### FlyDSL {version}",
            "",
            "| Faster sizes | Mean change | Worst change |",
            "| ---: | ---: | ---: |",
            f"| {summary(values)} |",
            "",
            "| M | GPU | Launches | MiB | Previous µs | New µs | Faster trials | Change | Worst trial |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *table,
        ]
    lines += [
        "",
        "## Wide M=64 diagnostics",
        "",
        "Each projection ran on both cards and both compilers. Each sample uses the median of 13 graph rounds. The table gives the range across the four runs for the time relative to each device’s 85% fused layer budget. A positive number is over budget. Conversion time and the layer gap in microseconds are medians across the runs.",
        "",
        "Where the counter column says Yes, standalone WMMA clears its split-K counters in a separate launch. The full layer clears them during conversion. These standalone times cannot be added to predict layer time.",
        "",
        "| N | K | Counters | Convert µs | Prepared WMMA vs budget | Full layer vs budget | Layer gap µs |",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: |",
        *wide_table(archive),
    ]
    (HERE / "grid-trials.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
