"""Summarize the grid-order and medium-batch tile searches."""

import csv
import gzip
import json
from collections import defaultdict
from statistics import median

from catalog import HERE
from handoff_search import comparisons, summary

TOPICS = {
    "a": "Consecutive output tiles",
    "b": "Traversal and cache hints",
    "c": "Tiles for 128 tokens",
    "d": "Tiles for 96 tokens",
    "e": "Full-height tiles for narrow projections",
    "f": "Partial sums and activation loads",
    "g": "96-row tile boundaries",
}


def main():
    def link(label, name):
        return f"[{label}](gfx1201-vllm-order-{name})"

    with gzip.open(HERE / "gfx1201-vllm-order-search.json.gz") as f:
        data = json.load(f)
    with gzip.open(HERE / "gfx1201-vllm-hints.json.gz") as f:
        prior = json.load(f)
    assert all(
        run["sha256"]["rdna4/" + k] == digest
        for run in prior.values()
        for k, digest in data["base"].items()
    )
    lines = [
        "# R9700 · Split-K grid order and tile comparisons",
        "",
        "[Experiment notes](../../../../../../../experiments/nvfp4-rdna4/README.md#split-k-grid-order-and-medium-batches-in-vllm) · "
        + link("All comparisons", "trials.csv")
        + " · "
        + link("Graph samples and builds", "search.json.gz"),
        "",
        "Each comparison uses paired HIP graph timings against the [previous selector](hints.md). Negative changes mean less time. Means include all eligible candidates and use the geometric mean of the median paired time ratios. Rejected builds had a register spill or scratch allocation.",
        "",
        "| FlyDSL | Sweep | Builds | Rejected | Faster / timed | Mean change | Best | Worst |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = []
    best = defaultdict(list)
    for tag, screen in data["screens"].items():
        v = {"13": "0.5.5", "41": "0.4.1"}[tag[1:]]
        values = []
        for r, ref, b, ratio in comparisons(screen):
            cfg = r["config"]
            row = dict(
                flydsl=v,
                sweep=tag[0],
                gpu=r["gpu"],
                build=r["i"],
                variant=b["v"],
                m=r["m"],
                n=r["n"],
                k=r["k"],
                reference_us=median(ref["times"]),
                candidate_us=median(r["times"]),
                paired_change_pct=100 * (ratio - 1),
                relative_l2=r["relative_l2"],
                vgprs=b["vgpr_count"],
                lds_bytes=b["group_segment_fixed_size"],
                **cfg,
            )
            values.append(ratio)
            best[tag, r["m"], r["n"], r["k"]].append(row)
            rows.append(row)
        builds = screen["builds"]
        name = f"{v} | {tag[0]} · {TOPICS[tag[0]]} | {len(builds)} | {sum(not b['ok'] for b in builds)}"
        lines.append(summary(name, values))
    lines.extend(
        [
            "",
            "## Fastest candidate per search shape",
            "",
            "The winner of a sweep is a screening result. Adoption requires independent comparisons. Look up a build in the CSV by sweep, compiler and build number.",
            "",
            "| FlyDSL | Sweep | M | N | K | Build | Faster / timed | Control µs | Candidate µs | Paired change |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, group in sorted(best.items()):
        r = min(group, key=lambda row: row["paired_change_pct"])
        lines.append(
            f"| {r['flydsl']} | {r['sweep']} | {r['m']} | {r['n']} | {r['k']} | {r['build']} | {sum(t['paired_change_pct'] < 0 for t in group)}/{len(group)} | {r['reference_us']:.2f} | {r['candidate_us']:.2f} | {r['paired_change_pct']:+.2f}% |"
        )
    (HERE / "order-trials.md").write_text("\n".join(lines) + "\n")
    with (HERE / "gfx1201-vllm-order-trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {
                k: round(val, 7) if isinstance(val, float) else val
                for k, val in row.items()
            }
            for row in rows
        )


if __name__ == "__main__":
    main()
