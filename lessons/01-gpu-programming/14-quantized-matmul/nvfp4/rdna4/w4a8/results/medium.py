"""Rebuild the 96-row WMMA and small-grid comparison."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from catalog import HERE, PROJECTIONS, TOKENS
from hints import VERSIONS, paired, roofs

ARCHIVE = HERE / "gfx1201-vllm-medium.json.gz"


WIDE = [p for p in PROJECTIONS if p[0] > 1024]
EXTRA = [
    (1088, 6144),
    (1280, 8192),
    (1536, 2048),
    (1792, 4096),
    (2048, 3072),
    (2048, 4096),
    (2048, 6144),
    (2048, 14336),
    (2048, 32768),
    (2112, 5120),
    (2304, 8192),
    (2560, 2048),
    (3072, 4096),
    (3584, 8192),
    (4096, 2048),
    (4096, 4096),
    (4096, 6144),
    (4608, 2048),
    (5120, 3072),
    (5120, 4096),
    (6144, 2048),
    (7168, 3072),
    (8192, 2048),
    (8192, 4096),
    (8256, 6144),
    (9216, 4096),
    (9216, 8192),
    (12288, 2048),
    (12288, 14336),
    (16384, 8192),
    (24576, 6144),
    (1088, 3328),
    (2048, 3840),
    (3584, 3840),
    (1152, 8192),
    (1344, 5120),
    (1664, 7168),
    (1984, 8192),
    (1984, 16384),
    (2048, 5120),
    (2048, 10240),
    (2112, 4096),
    (2112, 14336),
    (3072, 2048),
    (3584, 3072),
    (4608, 3072),
    (4864, 8192),
    (5184, 2048),
    (6272, 5120),
    (7232, 5120),
    (8128, 4096),
    (8256, 3840),
    (10240, 3072),
    (14336, 2048),
    (16384, 14336),
    (17408, 5120),
    (18432, 3840),
    (22528, 5120),
    (25600, 8192),
    (32768, 5120),
]


def sizes(n, k):
    if (n, k) not in WIDE:
        return (65, 80, 96, 97, 128) if n <= 2048 else (65, 96, 97)
    if n == 2048:
        return range(64, 130)
    return (*range(64, 98), 128)


def assignments(n, k, m):
    # Each compiler covers every M. Repeat the endpoints and the
    # small down projection on both cards with opposite capture order.
    if (n, k) == (2048, 8192) or ((n, k) in WIDE and m in (65, 80, 96)):
        return [(i, t) for i in (0, 1) for t in (0, 1)]
    return [((n // 64 + k // 256 + m) % 2, 0)]


def collect(folder, backend):
    def records(pattern):
        return [
            json.loads(line)
            for f in sorted(folder.glob(pattern))
            for line in f.read_text().splitlines()
        ]

    return {
        "trials": records("medium-?.jsonl"),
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


def summary(version, key, rows, devices):
    m, n, k = key
    assert len(rows) == len(assignments(n, k, m))
    assert {(r["gpu"], r["trial"]) for r in rows} == set(assignments(n, k, m))
    if len(rows) > 1:
        assert {(r["gpu"], r["reverse"]) for r in rows} == {
            (i, b) for i in (0, 1) for b in (False, True)
        }
    cfg = rows[0]["config"]
    prev = rows[0]["previous"]
    assert all(r["config"] == cfg and r["previous"] == prev for r in rows)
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
        changed=cfg != prev,
        trials=len(rows),
        exact=sum(r["exact"] for r in rows),
        max_delta=max(r["delta"] for r in rows),
        tile=cfg["group_tile_m"],
        stage=cfg["stage_k"],
        previous_split=prev["split_k"],
        split=cfg["split_k"],
        hint=cfg["right_cache_modifier"],
        faster=sum(x < 0 for x in changes),
        worst_trial_pct=max(changes),
        max_relative_l2=max(max(r["relative_l2"]) for r in rows),
        **{name: median(values) for name, values in stats.items()},
    )


def coverage(v, results, previous, devices, catalog=None):
    def row(t, source):
        return (
            float(t["after_ideal_pct"]),
            float(t["after_fused_pct"]),
            float(t["after_us"]),
            source,
        )

    with (HERE / "gfx1201-vllm-mixed.csv").open() as f:
        old = {
            (int(t["m"]), int(t["n"]), int(t["k"])): row(t, "mixed")
            for t in csv.DictReader(f)
            if t["flydsl"] == v
        }
    assert len(old) == 399
    for r in previous["kv"]:
        key = r["m"], r["n"], r["k"]
        ideal, fused = roofs(*key, devices[str(r["shard"])])
        us = median(r["after_layer"])
        old[key] = (100 * ideal / us, 100 * fused / us, us, "reuse")
    with (HERE / "gfx1201-vllm-hints.csv").open() as f:
        for r in csv.DictReader(f):
            key = int(r["m"]), int(r["n"]), int(r["k"])
            if r["flydsl"] == v and r["changed"] == "True" and key in old:
                old[key] = row(r, "hints")
    new = old.copy()
    for r in results:
        if r["changed"] and r["m"] in TOKENS and (r["n"], r["k"]) in PROJECTIONS:
            new[r["m"], r["n"], r["k"]] = row(r, "medium")
    assert len(new) == 399 and sum(new[k] != old[k] for k in new) == 1
    if catalog is not None:
        for (m, n, k), (ideal, fused, us, source) in sorted(new.items()):
            catalog.append(
                {
                    "flydsl": v,
                    "projection": PROJECTIONS[n, k],
                    "m": m,
                    "n": n,
                    "k": k,
                    "layer_us": round(us, 6),
                    "ideal_pct": round(ideal, 6),
                    "fused_pct": round(fused, 6),
                    "source": source,
                }
            )

    def count(d, i):
        return sum(value[i] >= 85 for value in d.values())

    return f"| {v} | {count(old, 0)} → {count(new, 0)} | {count(old, 1)} → {count(new, 1)} |"


def catalog_report(catalog):
    lines = [
        "# R9700 · Coverage after medium-batch tuning",
        "",
        "[All layer timings](gfx1201-vllm-medium-catalog.csv) · [Latest comparison](medium.md) · [Roofline definitions](README.md#roofline-definitions)",
        "",
        "This estimate combines the most recent measurements for each changed schedule. Each compiler has 374 entries from the [full sweep](mixed.md), 21 from [KV-A buffer reuse](reuse.md), three from [split-K read hints](hints.md) and one from [medium batches](medium.md). The CSV names the source for each measurement. Values are complete BF16 layer times under HIP graph replay.",
        "",
        "The tables give the median efficiency and count of results reaching at least 85% for each roofline. Values above 95% also count. Shapes have equal weight. Each projection covers 21 token counts, and each token count covers 19 projections.",
    ]
    for v in VERSIONS:
        rows = [r for r in catalog if r["flydsl"] == v]
        assert [
            sum(r["source"] == s for r in rows)
            for s in ["mixed", "reuse", "hints", "medium"]
        ] == [374, 21, 3, 1]
        for axis, label in [("projection", "Projection"), ("m", "M")]:
            lines.extend(
                [
                    "",
                    f"## FlyDSL {v} by {label.lower()}",
                    "",
                    "| "
                    + label
                    + " | Median ideal | ≥85% ideal | Median fused | ≥85% fused | Lowest fused |",
                    "| --- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            groups = defaultdict(list)
            for r in rows:
                groups[r[axis]].append(r)
            for name, group in [("All", rows), *sorted(groups.items())]:
                low = min(group, key=lambda r: r["fused_pct"])
                where = f"M={low['m']}" if axis == "projection" else low["projection"]
                lines.append(
                    f"| {name} | {median(r['ideal_pct'] for r in group):.1f}% | {sum(r['ideal_pct'] >= 85 for r in group)}/{len(group)} | {median(r['fused_pct'] for r in group):.1f}% | {sum(r['fused_pct'] >= 85 for r in group)}/{len(group)} | {low['fused_pct']:.1f}% at {where} |"
                )
    (HERE / "medium-catalog.md").write_text("\n".join(lines) + "\n")
    with (HERE / "gfx1201-vllm-medium-catalog.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(catalog[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(catalog)


def validate(run, prior):
    assert {
        name
        for name, digest in run["sha256"].items()
        if prior["sha256"][name] != digest
    } == {"rdna4/config.py", "rdna4/wmma.py"}
    builds = {(r["m"], r["n"], r["k"]): r for r in run["isa"]}
    assert len(builds) == len(run["isa"])
    assert all(
        b[name] == 0
        for b in builds.values()
        for name in [
            "vgpr_spill_count",
            "sgpr_spill_count",
            "private_segment_fixed_size",
            "scratch_ops",
        ]
    )
    cases = defaultdict(list)
    used = set()
    for r in run["trials"]:
        m, n, k = r["m"], r["n"], r["k"]
        assert 0 <= max(r["relative_l2"]) < 0.005 and 0 <= r["delta"] < 0.005
        assert r["exact"] or r["config"]["split_k"] != r["previous"]["split_k"]
        assert n * k * 9 // 16 * r["rotation"] >= 128 * 2**20
        assert r["catalog"] == ((n, k) in WIDE)
        for label in ("after_layer", "previous_layer"):
            assert len(r[label]) == 13 and min(r[label]) > 0
        if r["config"] != r["previous"]:
            key = r["config"]["group_tile_m"], n, k
            assert builds[key]["config"] == r["config"]
            used.add(key)
            assert 65 <= m <= 96 or (97 <= m <= 128 and n <= 2048)
        cases[m, n, k].append(r)
    assert used == set(builds)
    assert set(cases) == {(m, n, k) for n, k in WIDE + EXTRA for m in sizes(n, k)}
    assert {
        (m, n, k)
        for (m, n, k), rows in cases.items()
        if rows[0]["config"] != rows[0]["previous"] and m in TOKENS and (n, k) in WIDE
    } == {(128, 2048, 8192)}
    return cases


def group_line(name, group):
    gains = [r["paired_change_pct"] / 100 for r in group]
    return f"| {name} | {sum(x < 0 for x in gains)}/{len(group)} | {geometric_mean(1 + x for x in gains) - 1:+.2%} | {max(gains):+.2%} | {median(r['previous_fused_pct'] for r in group):.1f}% → {median(r['after_fused_pct'] for r in group):.1f}% | {sum(r['previous_fused_pct'] >= 85 for r in group)} → {sum(r['after_fused_pct'] >= 85 for r in group)} |"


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
    prior = json.loads(
        gzip.decompress((HERE / "gfx1201-vllm-hints.json.gz").read_bytes())
    )
    lines = [
        "# R9700 · Medium-batch WMMA measurements",
        "",
        "[Selector decision](medium.md) · [All shapes](gfx1201-vllm-medium.csv) · [Paired samples and assembly metadata](gfx1201-vllm-medium.json.gz) · [Candidate trials](order-trials.md)",
        "",
        "Each comparison includes BF16 conversion, WMMA and BF16 output. The change uses the median of paired time ratios per trial and then the median over trials per shape. Groups use the geometric mean over shapes. Negative means faster. The coverage columns use the measured fused reference.",
        "",
        "| FlyDSL and shapes | Faster / tested | Mean change | Worst change | Median fused | ≥85% fused |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    output = []
    tables = []
    estimates = []
    catalog = []
    checks = []
    for version, run in runs.items():
        cases = validate(run, prior[version])
        results = [
            summary(version, key, rows, devices) for key, rows in sorted(cases.items())
        ]
        output.extend(results)
        estimates.append(
            coverage(version, results, previous[version], devices, catalog)
        )
        for label, test in [
            (
                "17 projections, M=65–96",
                lambda r: (r["n"], r["k"]) in WIDE and 65 <= r["m"] <= 96,
            ),
            (
                "SmolLM2 down, M=97–128",
                lambda r: (r["n"], r["k"]) == (2048, 8192) and 97 <= r["m"] <= 128,
            ),
            (
                "Other changed sizes",
                lambda r: r["changed"] and (r["n"], r["k"]) in EXTRA,
            ),
            ("Unchanged controls", lambda r: not r["changed"]),
        ]:
            lines.append(
                group_line(f"{version} · {label}", [r for r in results if test(r)])
            )
        checks.append(
            f"| {version} | {len(run['isa'])} | {max(r['vgpr_count'] for r in run['isa'])} | {max(r['group_segment_fixed_size'] for r in run['isa'])} | 0 | {sum(r['exact'] for r in results)}/{len(run['trials'])} | {max(r['max_delta'] for r in results):.6f} | {max(r['max_relative_l2'] for r in results):.6f} |"
        )
        tables.extend(
            [
                "",
                f"## FlyDSL {version} at M=96 and on SmolLM2 down",
                "",
                "| Projection | N × K | M | Stage K | Splits | Graph µs | Paired change | Ideal | Fused |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in results:
            shape = r["n"], r["k"]
            if (r["m"] == 96 and shape in WIDE) or (
                shape == (2048, 8192) and r["m"] in (65, 80, 97, 112, 128)
            ):
                tables.append(
                    f"| {r['projection']} | {r['n']} × {r['k']} | {r['m']} | {r['stage']} | {r['previous_split']} → {r['split']} | {r['previous_us']:.2f} → {r['after_us']:.2f} | {r['paired_change_pct']:+.2f}% | {r['previous_ideal_pct']:.1f}% → {r['after_ideal_pct']:.1f}% | {r['previous_fused_pct']:.1f}% → {r['after_fused_pct']:.1f}% |"
                )
    lines.extend(
        [
            "",
            "## Estimated coverage across the original 399 shapes",
            "",
            "Only SmolLM2 down at M=128 changes in the [full catalog](medium-catalog.md). Its timing replaces the archived measurement. The other 398 retain their results from the [catalog run](mixed.md), [workspace update](reuse.md) and [read hint comparison](hints.md).",
            "",
            "| FlyDSL | ≥85% ideal | ≥85% fused |",
            "| --- | ---: | ---: |",
            *estimates,
            "",
            "## Compiled WMMA and numerical checks",
            "",
            "| FlyDSL | Builds | Max VGPRs | Max LDS bytes | Spills or scratch | Exact final outputs | Max change, relative L2 | Max FP32 error, relative L2 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *checks,
            *tables,
        ]
    )
    catalog_report(catalog)
    if args.data:
        ARCHIVE.write_bytes(
            gzip.compress(json.dumps(runs, separators=(",", ":")).encode(), mtime=0)
        )
    (HERE / "medium-tables.md").write_text("\n".join(lines) + "\n")
    with (HERE / "gfx1201-vllm-medium.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            for row in output
        )


if __name__ == "__main__":
    main()
