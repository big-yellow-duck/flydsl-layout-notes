"""Summarize narrow dot, BA conversion and WMMA trials from the R9700 archives."""

import gzip
import json
from collections import defaultdict
from statistics import geometric_mean, median

from catalog import HERE


def paired(after, before):
    assert len(after) == len(before) and min(after + before) > 0
    return median(x / y for x, y in zip(after, before, strict=True))


def trials(screen):
    control = {}
    clean = {r["i"] for r in screen["isa"] if r["ok"]}
    for row in screen["rows"]:
        device = row["gpu"]
        if not row["opt"]:
            control[device] = row
            continue
        base = control[device]
        for key in ("m", "n", "k", "seed", "rotation"):
            assert row[key] == base[key]
        assert row["relative_l2"] < 0.005 and row["opt"] in clean
        yield row, paired(row["times"], base["times"])


def summary(values):
    return (
        f"{sum(t < 1 for t in values)}/{len(values)} | "
        f"{geometric_mean(values) - 1:+.2%} | {max(values) - 1:+.2%}"
    )


def selected(r):
    limit = 6144 if r["n"] < 256 else 8192
    return r["n"] <= 1024 and r["k"] % 512 == 0 and r["k"] <= limit


def main():
    with gzip.open(HERE / "gfx1201-vllm-ba-search.json.gz") as f:
        data = json.load(f)
    lines = [
        "# BA and KV-A selector trials",
        "",
        "[Layer results](ba.md) · [Candidate settings and graph samples](gfx1201-vllm-ba-search.json.gz)",
        "",
        "## Candidate selection",
        "",
        "The [experiment log](../../../../../../../experiments/nvfp4-rdna4/README.md) describes the screens. Each comparison uses the median of paired latency ratios in randomized HIP graph rounds. Group means are geometric. Negative percentages mean less time.",
        "",
        "| Screen | Faster comparisons | Mean change | Worst change |",
        "| --- | ---: | ---: | ---: |",
    ]
    count = 0
    for key, screen in data.items():
        if not isinstance(screen, dict):
            continue
        values = [t for _, t in trials(screen)]
        count += len(values)
        lines.append(f"| {key} | {summary(values)} |")
    assert count == 5164
    lines += [
        "",
        "## Selected schedules",
        "",
        "These comparisons were used to choose the dispatch boundaries. The h and j sweeps include different selections of M at overlapping N and K values. Counts refer to comparisons within each sweep. The l sweeps replay a selection of sensitive sizes on both cards with the complete rotation.",
        "",
        "| FlyDSL | Screen | Schedule | Faster comparisons | Mean change | Worst change |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    versions = (("0.4.1", "41"), ("0.5.5", "13"))
    for v, tag in versions:
        for prefix in ("h", "j", "l"):
            for keep in (True, False):
                values = [
                    t for r, t in trials(data[prefix + tag]) if selected(r) == keep
                ]
                label = "Consecutive K16" if keep else "Outside selected range"
                lines.append(f"| {v} | {prefix + tag} | {label} | {summary(values)} |")
        for prefix, low, high, opt in (
            ("d", 11, 16, 33),
            ("d", 17, 40, 33),
            ("d", 41, 80, 41),
            ("i", 161, 256, 501),
        ):
            values = [
                t
                for r, t in trials(data[prefix + tag])
                if r["opt"] == opt and low <= r["m"] <= high
            ]
            lines.append(
                f"| {v} | {prefix + tag} | BA M={low}–{high}, option {opt} | {summary(values)} |"
            )
    lines += [
        "",
        "## Independent repeats",
        "",
        "Each card replays both selectors twice at each size, switching capture order. The graphs alternate two BF16 inputs and rotate 486 BA or 58 KV-A weights for 13 measured rounds after three warmups. The final column gives the median over four trials.",
    ]
    for version, tag in versions:
        repeats = defaultdict(dict)
        for r in data["balanced" + tag]:
            assert len(r["after_layer"]) == 13 and max(r["relative_l2"]) < 0.005
            assert r["rotation"] == (486 if r["n"] == 96 else 58)
            repeats[r["n"], r["m"]][r["gpu"], r["reverse"]] = paired(
                r["after_layer"], r["previous_layer"]
            )
        assert len(repeats) == 53
        lines += [
            "",
            f"### FlyDSL {version}",
            "",
            "| N | M | GPU 0, previous first | GPU 0, current first | GPU 1, previous first | GPU 1, current first | Median |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for (n, m), group in sorted(repeats.items()):
            assert len(group) == 4
            cells = [group[g, r] for g in (0, 1) for r in (False, True)]
            row = " | ".join(f"{t - 1:+.2%}" for t in (*cells, median(cells)))
            lines.append(f"| {n} | {m} | {row} |")
    (HERE / "ba-trials.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
