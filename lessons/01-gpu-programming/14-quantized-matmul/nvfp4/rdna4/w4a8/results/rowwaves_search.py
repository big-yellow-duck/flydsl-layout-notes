"""Rebuild the row-wave comparison from compiler audits and paired HIP graphs."""

import gzip
import json
from collections import defaultdict
from statistics import geometric_mean, median

from catalog import HERE


def paired(after, before):
    assert len(after) == len(before) and min(after + before) > 0
    return median(x / y for x, y in zip(after, before, strict=True))


def trials(screen):
    controls = {}
    for r in screen["rows"]:
        gpu = r["gpu"]
        if r["i"] < 0:
            controls[gpu] = r
            continue
        ref = controls[gpu]
        meta = screen["builds"][r["i"]]
        assert meta["ok"] and r["config"] == meta["config"]
        assert all(r[k] == ref[k] for k in ("m", "n", "k"))
        yield r, paired(r["times"], ref["times"])


def repeats(run):
    times = defaultdict(list)
    for r in run["repeats"]:
        assert max(r["relative_l2"]) < 0.005
        assert len(r["after_layer"]) == 13
        times[r["n"], r["k"], r["m"]].append(
            paired(r["after_layer"], r["previous_layer"])
        )
    return times


def changes(ratios):
    return (
        f"{sum(q < 1 for q in ratios)}/{len(ratios)} | "
        f"{geometric_mean(ratios) - 1:+.2%} | {max(ratios) - 1:+.2%}"
    )


def main():
    with gzip.open(HERE / "gfx1201-vllm-rowwaves-search.json.gz") as f:
        data = json.load(f)
    lines = [
        "# R9700 · Row waves and K stages",
        "",
        "[Selector and rooflines](rowwaves.md) · [Raw trials and ISA](gfx1201-vllm-rowwaves-search.json.gz)",
        "",
        "Negative changes mean lower BF16 layer latency. Each comparison uses the median of paired HIP graph time ratios. Means across comparisons are geometric. The control is the [previous selector](grid.md).",
        "",
        "## Search",
        "",
        "Each build specializes one schedule for one N and K. Each timed comparison adds an M. We dropped builds with register spills, scratch instructions or private storage before timing. Screens a–c used 11 measured rounds and the remaining screens used nine. Each round timed three replays after three warmups.",
        "",
        "| FlyDSL | Screen | Builds | Rejected | Faster comparisons | Mean | Worst |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for version, run in data.items():
        for code, screen in sorted(run["screens"].items()):
            builds = screen["builds"]
            ratios = [q for _, q in trials(screen)]
            assert len(ratios) == sum(len(r["ms"]) for r in builds if r["ok"])
            lines.append(
                f"| {version} | {code} | {len(builds)} | {sum(not r['ok'] for r in builds)} | {changes(ratios)} |"
            )
    lines.extend(
        [
            "",
            "See the [experiment notes](../../../../../../../experiments/nvfp4-rdna4/README.md) for the schedule families. These totals include deliberately slow alternatives outside the selected regions.",
            "",
            "## Dispatch boundaries",
            "",
            "These rows isolate the two-buffer candidate across all widths and K values in screens d, f and g. Each screen tested M=33, 48, 56 and 64. For repeated points the table uses the median ratio at each M. The last column shows whether the tuned BF16 selector uses this candidate, including the activation conversion eligibility check.",
            "",
            "| FlyDSL | N | K | Faster sizes | Mean | Worst | Selected |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for version, run in data.items():
        groups = defaultdict(lambda: defaultdict(list))
        for code in "dfg":
            for r, q in trials(run["screens"][code]):
                if r["config"]["lds_buffers"] == 2:
                    groups[r["n"], r["k"], r["selected"]][r["m"]].append(q)
        for (n, k, selected), sizes in sorted(groups.items()):
            assert len(sizes) == 4
            ratios = list(map(median, sizes.values()))
            lines.append(
                f"| {version} | {n} | {k} | {changes(ratios)} | {'yes' if selected else 'no'} |"
            )
    lines.extend(
        [
            "",
            "## Independent repeats",
            "",
            "Each of two GPUs ran both capture orders. Every trial used 13 paired rounds and rotated at least 128 MiB of weights and scales. The four ratios per size have equal weight in the median. The maximum sampled relative L2 error covers both selectors.",
            "",
            "| FlyDSL | N | K | M | Faster trials | Median | Best | Worst | Max error |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for version, run in data.items():
        for (n, k, m), ratios in sorted(repeats(run).items()):
            assert len(ratios) == 4
            error = max(
                max(r["relative_l2"])
                for r in run["repeats"]
                if (r["n"], r["k"], r["m"]) == (n, k, m)
            )
            lines.append(
                f"| {version} | {n} | {k} | {m} | {sum(q < 1 for q in ratios)}/4 | {median(ratios) - 1:+.2%} | {min(ratios) - 1:+.2%} | {max(ratios) - 1:+.2%} | {error:.6f} |"
            )
    (HERE / "rowwaves-trials.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
