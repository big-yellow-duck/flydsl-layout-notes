"""Rebuild the split-K cache comparison and update the catalog estimate."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import geometric_mean, median

from catalog import HERE, PROJECTIONS, TOKENS

ARCHIVE = HERE / "gfx1201-vllm-hints.json.gz"
VERSIONS = ("0.4.1", "0.5.5")
TARGETS = {(4096, 14336), (5120, 14336), (5120, 17408)}


def collect(folder, backend):
    def records(pattern):
        return [
            json.loads(line)
            for f in sorted(folder.glob(pattern))
            for line in f.read_text().splitlines()
        ]

    return {
        "trials": records("hints-?.jsonl"),
        "isa": records("audit-*.jsonl"),
        "sha256": {
            name: hashlib.sha256((backend / name).read_bytes()).hexdigest()
            for name in (
                "rdna4/config.py",
                "rdna4/activation.py",
                "rdna4/wmma.py",
                "rdna4_flydsl.py",
            )
        },
    }


def roofs(m, n, k, gpu):
    bw = max(t["gbps"] for t in gpu["samples"])
    rate = next(float(t["tflops"]) for t in gpu["loops"] if t["mode"] == "both")
    size = n * k * 9 // 16 + 4 + 2 * m * (n + k)
    work = 2 * m * n * k
    return max(size / 640e3, work / 383e6), max(size / (bw * 1e3), work / (rate * 1e6))


def validate(run, previous):
    assert [
        name for name, sha in run["sha256"].items() if previous["sha256"][name] != sha
    ] == ["rdna4/config.py"]
    lookup = {(r["m"], r["n"], r["k"]): r for r in run["isa"]}
    assert len(run["isa"]) == len(lookup) == 170
    assert set(lookup) == set(
        product((48, 64), range(4096, 5121, 64), range(13312, 17409, 1024))
    )
    for b in lookup.values():
        assert b["config"]["right_cache_modifier"] == 4 and b["config"]["split_k"] == 2
        assert all(
            b[name] == 0
            for name in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "scratch_ops",
                "private_segment_fixed_size",
            )
        )
    trials = defaultdict(list)
    for row in run["trials"]:
        m, n, k = row["m"], row["n"], row["k"]
        assert row["catalog"] == ((n, k) in TARGETS)
        assert 0 <= min(row["relative_l2"]) <= max(row["relative_l2"]) < 0.005
        assert row["rotation"] * n * k * 9 // 16 >= 128 * 2**20
        for key in ("previous_layer", "after_layer"):
            assert len(row[key]) == 13 and min(row[key]) > 0
        selected = 33 <= m <= 64 and 4096 <= n <= 5120 and 13312 <= k <= 17408
        if selected:
            assert row["previous"]["right_cache_modifier"] == 6
            assert row["config"] == dict(row["previous"], right_cache_modifier=4)
            assert lookup[48 if m <= 48 else 64, n, k]["config"] == row["config"]
        else:
            assert row["config"] == row["previous"]
        trials[m, n, k].append(row)
    assert len(trials) == 198
    assert all((m, n, k) in trials for m in range(32, 66) for n, k in TARGETS)
    return trials


def paired(row):
    return median(y / x for x, y in zip(row["previous_layer"], row["after_layer"]))


def summary(version, key, rows, devices):
    m, n, k = key
    assert len(rows) == 4 and {(r["gpu"], r["reverse"]) for r in rows} == set(
        product((0, 1), (True, False))
    )
    stats = defaultdict(list)
    for r in rows:
        ideal, fused = roofs(m, n, k, devices[str(r["gpu"])])
        for label in ("previous", "after"):
            t = median(r[label + "_layer"])
            stats[label + "_us"].append(t)
            stats[label + "_ideal_pct"].append(100 * ideal / t)
            stats[label + "_fused_pct"].append(100 * fused / t)
        stats["us_to_85_fused"].append(max(0, t - fused / 0.85))
        stats["paired_change_pct"].append(100 * (paired(r) - 1))
    changes = stats["paired_change_pct"]
    return dict(
        flydsl=version,
        projection=PROJECTIONS.get((n, k), "Extra"),
        m=m,
        n=n,
        k=k,
        changed=rows[0]["config"] != rows[0]["previous"],
        faster=sum(x < 0 for x in changes),
        worst_trial_pct=max(changes),
        max_relative_l2=max(max(r["relative_l2"]) for r in rows),
        **{name: median(values) for name, values in stats.items()},
    )


def coverage(v, results, previous, devices):
    with (HERE / "gfx1201-vllm-mixed.csv").open() as f:
        old = {
            (int(r["m"]), int(r["n"]), int(r["k"])): (
                float(r["after_ideal_pct"]),
                float(r["after_fused_pct"]),
            )
            for r in csv.DictReader(f)
            if r["flydsl"] == v
        }
    assert len(old) == 399
    for r in previous["kv"]:
        key = r["m"], r["n"], r["k"]
        old[key] = tuple(
            100 * t / median(r["after_layer"])
            for t in roofs(*key, devices[str(r["shard"])])
        )
    new = old.copy()
    for r in results:
        if r["changed"] and r["m"] in TOKENS and (r["n"], r["k"]) in PROJECTIONS:
            new[r["m"], r["n"], r["k"]] = r["after_ideal_pct"], r["after_fused_pct"]
    assert len(new) == 399 and sum(new[k] != old[k] for k in new) == 3

    def count(d, i):
        return sum(value[i] >= 85 for value in d.values())

    return f"| {v} | {count(old, 0)} → {count(new, 0)} | {count(old, 1)} → {count(new, 1)} |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs=2, metavar=("DIR041", "DIR055"))
    parser.add_argument("--backend", type=Path)
    args = parser.parse_args()
    if args.data:
        if not args.backend:
            parser.error("--data requires --backend")
        runs = {v: collect(d, args.backend) for v, d in zip(VERSIONS, args.data)}
    else:
        runs = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    assert list(runs) == list(VERSIONS)
    devices = json.loads(
        gzip.decompress((HERE / "gfx1201-vllm-initial.json.gz").read_bytes())
    )["devices"]
    previous = json.loads(
        gzip.decompress((HERE / "gfx1201-vllm-reuse.json.gz").read_bytes())
    )
    lines = [
        "# R9700 · Split-K read hint measurements",
        "",
        "[Selector decision](hints.md) · [All 198 shapes per compiler](gfx1201-vllm-hints.csv) · [Paired graph samples and ISA metadata](gfx1201-vllm-hints.json.gz)",
        "",
        "Changes are computed within pairs before aggregating. A negative change means lower latency. The worst shape uses the median over four trials. Each trial has 13 paired rounds.",
        "",
        "| FlyDSL | Group | Faster shapes | Faster trials | Mean change | Worst shape |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    output = []
    checks = []
    per_card = []
    estimates = []
    for version, run in runs.items():
        trials = validate(run, previous[version])
        results = [
            summary(version, key, rows, devices) for key, rows in sorted(trials.items())
        ]
        output.extend(results)
        for gpu, reverse in product((0, 1), (False, True)):
            ratios = [
                paired(r)
                for r in run["trials"]
                if r["gpu"] == gpu
                and r["reverse"] == reverse
                and r["config"] != r["previous"]
            ]
            assert len(ratios) == 164
            first = "New" if reverse else "Previous"
            per_card.append(
                f"| {version} | {gpu} | {first} | {sum(x < 1 for x in ratios)}/{len(ratios)} | {geometric_mean(ratios) - 1:+.2%} |"
            )
        for label, test in [
            ("All changed shapes", lambda r: r["changed"]),
            (
                "Three MLPs, M=33–64",
                lambda r: r["changed"] and (r["n"], r["k"]) in TARGETS,
            ),
            (
                "Additional changed shapes",
                lambda r: r["changed"] and (r["n"], r["k"]) not in TARGETS,
            ),
            ("Unchanged controls", lambda r: not r["changed"]),
        ]:
            subset = [r for r in results if test(r)]
            changes = [r["paired_change_pct"] / 100 for r in subset]
            lines.append(
                f"| {version} | {label} | {sum(x < 0 for x in changes)}/{len(changes)} | {sum(r['faster'] for r in subset)}/{len(subset) * 4} | {geometric_mean(1 + x for x in changes) - 1:+.2%} | {max(changes):+.2%} |"
            )
        estimates.append(coverage(version, results, previous[version], devices))
        checks.append(
            f"| {version} | {len(run['isa'])} | {max(b['vgpr_count'] for b in run['isa'])} | {max(b['group_segment_fixed_size'] for b in run['isa'])} | 0 | {max(r['max_relative_l2'] for r in results):.6f} |"
        )
    lines.extend(
        [
            "",
            "## Changed shapes by card and capture order",
            "",
            "Each row uses one trial per changed shape. The replay order is shuffled independently of capture order.",
            "",
            "| FlyDSL | GPU | Captured first | Faster trials | Mean change |",
            "| --- | ---: | --- | ---: | ---: |",
            *per_card,
            "",
            "## Catalog projections at the tile boundaries",
            "",
            "| FlyDSL | Projection | M | Graph µs | Paired change | Ideal | Fused | µs to 85% fused |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in sorted(output, key=lambda r: (r["flydsl"], r["n"], r["k"], r["m"])):
        if (r["n"], r["k"]) in TARGETS and r["m"] in (33, 48, 49, 64):
            lines.append(
                f"| {r['flydsl']} | {r['projection']} | {r['m']} | {r['previous_us']:.2f} → {r['after_us']:.2f} | {r['paired_change_pct']:+.2f}% | {r['previous_ideal_pct']:.1f}% → {r['after_ideal_pct']:.1f}% | {r['previous_fused_pct']:.1f}% → {r['after_fused_pct']:.1f}% | {r['us_to_85_fused']:.2f} |"
            )
    lines.extend(
        [
            "",
            "## Estimated coverage across 399 shapes",
            "",
            "Only three catalog entries use the new hint. This estimate replaces their times with the new measurements and keeps the [prior KV-A](reuse.md) and [other catalog](mixed.md) measurements. The control column uses the archived times from those earlier runs.",
            "",
            "| FlyDSL | ≥85% ideal | ≥85% fused |",
            "| --- | ---: | ---: |",
            *estimates,
            "",
            "## Compiled WMMA checks and output error",
            "",
            "| FlyDSL | Builds | Max VGPRs | Max LDS bytes | Spills and scratch operations | Max relative L2 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            *checks,
        ]
    )
    if args.data:
        ARCHIVE.write_bytes(
            gzip.compress(json.dumps(runs, separators=(",", ":")).encode(), mtime=0)
        )
    (HERE / "hints-tables.md").write_text("\n".join(lines) + "\n")
    with (HERE / "gfx1201-vllm-hints.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            for row in output
        )


if __name__ == "__main__":
    main()
