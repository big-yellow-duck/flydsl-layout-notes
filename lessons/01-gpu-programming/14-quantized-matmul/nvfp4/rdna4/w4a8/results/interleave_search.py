"""Replay the workgroup split-K search and cross-card trial summaries on CPU."""

import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

HERE = Path(__file__).resolve().parent
NAME = "gfx1201-vllm-interleave"
RESOURCES = (
    "vgpr_spill_count",
    "sgpr_spill_count",
    "private_segment_fixed_size",
    "scratch_ops",
)


def ratio(a, b):
    assert min(a) > 0 and min(b) > 0
    return median(x / y for x, y in zip(a, b, strict=True))


def summary(label, rs):
    return (
        f"| {label} | {sum(t < 1 for t in rs)}/{len(rs)} | "
        f"{geometric_mean(rs) - 1:+.2%} | {min(rs) - 1:+.2%} to {max(rs) - 1:+.2%} |"
    )


def shape(r):
    return r["m"], r["n"], r["k"]


def screen(tag, run):
    builds = {r["i"]: r for r in run["isa"]}
    assert len(builds) == len(run["isa"])
    for r in builds.values():
        assert r["ok"] == (not any(r[k] for k in RESOURCES))
    groups = defaultdict(list)
    expected = {(i, m) for i, r in builds.items() if r["ok"] for m in r["ms"]}
    limit = 9 if tag.startswith("b") else 11
    control = None
    for r in run["rows"]:
        assert len(r["times"]) == limit
        if tag[0] in "isb":
            assert r["relative_l2"] < 0.005
        if r["i"] == -1:
            control = r
            continue
        assert control is not None
        assert control["gpu"] == r["gpu"] and shape(control) == shape(r)
        cfg = builds[r["i"]]
        expected.remove((r["i"], r["m"]))
        assert all(cfg[key] == r[key] for key in ("n", "k", "config"))
        t = ratio(r["times"], control["times"])
        group = cfg["v"]
        if tag.startswith("b"):
            group = "Selected" if r["selected"] else "Other"
        groups[group].append(t)
    assert not expected
    return groups


def repeat(version, main, rows):
    trials = defaultdict(dict)
    for r in rows:
        assert r["interleaved"] and max(r["relative_l2"].values()) < 0.005
        assert len(r["after_layer"]) == 13
        key = (r["gpu"], r["reverse"])
        values = trials[shape(r)]
        assert key not in values
        values[key] = ratio(r["after_layer"], r["previous_layer"])
    changed = {shape(r) for r in main["rows"] if r["interleaved"]}
    assert set(trials) == changed and len(changed) == 40
    for values in trials.values():
        assert set(values) == {(i, j) for i in (0, 1) for j in (True, False)}
    for n, k in sorted({(n, k) for _, n, k in trials}):
        data = [v.values() for (_, nn, kk), v in trials.items() if (nn, kk) == (n, k)]
        rs = [t for row in data for t in row]
        label = f"{version} | {n} × {k} | {sum(median(row) < 1 for row in data)}/{len(data)}"
        yield summary(label, rs)


def main():
    with gzip.open(HERE / f"{NAME}-search.json.gz", "rt") as f:
        search = json.load(f)
    with gzip.open(HERE / f"{NAME}.json.gz", "rt") as f:
        full = json.load(f)
    lines = [
        "# R9700 · Workgroup split-K trials",
        "",
        "[Main comparison](interleave.md) · [Variant definitions](../../../../../../../experiments/nvfp4-rdna4/README.md) · [Search samples](gfx1201-vllm-interleave-search.json.gz)",
        "",
        "## Capture order and device",
        "",
        "A trial is faster when the median paired time ratio is below one. Each shape has four trials across two cards and two capture orders. The faster-shape count applies the same test to the median of the four trial ratios.",
        "",
        "| FlyDSL | N × K | Faster shapes | Faster trials | Geometric mean change | Trial range |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ver, suffix in (("0.4.1", "41"), ("0.5.5", "13")):
        lines.extend(repeat(ver, full[ver], search[f"balanced{suffix}"]))
    lines.extend(
        [
            "",
            "## Candidate search",
            "",
            "Each change is relative to the prior selector in the same graph replay run. Negative values indicate lower latency. Series b groups cases by whether they fall inside the chosen ranges. Its timings informed those ranges. The independent replays above use the full weight rotation.",
            "",
            "| Series | Variant or range | Faster cases | Geometric mean change | Case range |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    count = 0
    for name, run in search.items():
        if name.startswith("balanced"):
            continue
        for v, rs in sorted(screen(name, run).items()):
            lines.append(summary(f"{name} | {v}", rs))
            count += len(rs)
    assert count == 1708
    (HERE / "interleave-trials.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
