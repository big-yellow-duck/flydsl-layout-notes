"""Summarize paired RDNA 4 graph trials for the 64-row selector."""

import csv
import gzip
import json
from collections import defaultdict
from statistics import geometric_mean, median

from catalog import HERE

STAGES = {
    "a": "LDS barrier placement",
    "q": "Activation stripes",
    "p": "Padded activation rows",
    "b": "Activation panels",
    "c": "Two K partitions per workgroup",
    "d": "Read cache combinations",
    "w": "Activation width",
    "e": "Weight cache hint by depth",
    "f": "Weight cache hint near boundaries",
}


def comparisons(data):
    builds = {r["i"]: r for r in data["builds"]}
    assert len(builds) == len(data["builds"])
    for build in builds.values():
        assert build["ok"] == all(
            build[name] == 0
            for name in (
                "private_segment_fixed_size",
                "vgpr_spill_count",
                "sgpr_spill_count",
                "scratch_ops",
            )
        )
    control = {}
    tested = set()
    for r in data["rows"]:
        gpu = r["gpu"]
        assert len(r["times"]) in (9, 11) and min(r["times"]) > 0
        if "relative_l2" in r:
            assert 0 <= r["relative_l2"] < 0.005
        if r["i"] == -1:
            control[gpu] = r
            continue
        previous = control[gpu]
        build = builds[r["i"]]
        assert build["ok"]
        assert all(previous[k] == r[k] for k in ("m", "n", "k"))
        assert build["k"] == r["k"]
        if "config" in build:
            assert r["config"] == build["config"] and r["n"] == build["n"]
            assert r["m"] in build["ms"]
        else:
            assert r["config"] == [build["width"], build["v"]]
        key = (r["m"], r["n"], r["k"], r["i"])
        assert key not in tested
        tested.add(key)
        ratio = median(
            a / b for a, b in zip(r["times"], previous["times"], strict=True)
        )
        yield r, previous, build, ratio
    assert {i for *_, i in tested} == {i for i, b in builds.items() if b["ok"]}


def summary(name, values):
    return f"| {name} | {sum(q < 1 for q in values)}/{len(values)} | {geometric_mean(values) - 1:+.2%} | {min(values) - 1:+.2%} | {max(values) - 1:+.2%} |"


def main():
    with gzip.open(HERE / "gfx1201-vllm-handoff-search.json.gz") as f:
        archive = json.load(f)
    screens = archive["screens"]
    lines = [
        "# R9700 · Timing the M=64 alternatives",
        "",
        "[Experiment notes](../../../../../../../experiments/nvfp4-rdna4/README.md#64-row-wmma-and-activation-trials-in-vllm) · [Per-candidate CSV](gfx1201-vllm-handoff-trials.csv) · [Graph samples and build data](gfx1201-vllm-handoff-search.json.gz)",
        "",
        "Every row compares full BF16 layer times against the [two-buffer checkout](reuse.md). Each individual measurement uses the median of paired time ratios. Aggregates are geometric means over the timed comparisons. A negative change indicates a latency reduction. Sweep means include the losing candidates.",
        "",
        "| FlyDSL | Sweep | Builds | Rejected | Faster / timed | Mean time change | Best | Worst |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    output = []
    grouped = defaultdict(lambda: defaultdict(list))
    for tag, data in screens.items():
        letter = tag[0]
        version = {"13": "0.5.5", "41": "0.4.1"}[tag[1:]]
        builds = data["builds"]
        values = []
        for r, base, meta, q in comparisons(data):
            values.append(q)
            if letter in ("e", "f"):
                assert r["config"] == dict(base["config"], right_cache_modifier=4)
                assert base["config"]["right_cache_modifier"] == 6
                grouped[version, letter][r["k"]].append(q)
            cfg = r["config"]
            output.append(
                {
                    "flydsl": version,
                    "sweep": letter,
                    "gpu": r["gpu"],
                    "trial_id": r["i"],
                    "variant": meta["v"],
                    "m": r["m"],
                    "n": r["n"],
                    "k": r["k"],
                    "reference_us": round(median(base["times"]), 5),
                    "candidate_us": round(median(r["times"]), 5),
                    "paired_change_pct": round(100 * (q - 1), 5),
                    "vgprs": meta["vgpr_count"],
                    "lds_bytes": meta["group_segment_fixed_size"],
                    "activation_width": meta.get("width", ""),
                    "activation_cache": cfg.get("left_cache_modifier", "")
                    if isinstance(cfg, dict)
                    else "",
                    "weight_cache": cfg.get("right_cache_modifier", "")
                    if isinstance(cfg, dict)
                    else "",
                }
            )
        title = f"{version} | {letter} · {STAGES[letter]} | {len(builds)} | {sum(not b['ok'] for b in builds)}"
        lines.append(summary(title, values))
    for (version, letter), depths in grouped.items():
        lines.extend(
            [
                "",
                f"## {version} · {STAGES[letter]}",
                "",
                "| K | Faster / tested | Mean time change | Best | Worst |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for k, values in sorted(depths.items()):
            lines.append(summary(k, values))
    with (HERE / "gfx1201-vllm-handoff-trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    (HERE / "handoff-trials.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
