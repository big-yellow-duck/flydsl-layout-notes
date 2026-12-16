"""Check paired HIP graph measurements and refresh coverage for short batches."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

import short_shapes
from catalog import HERE, PROJECTIONS, TOKENS
from hints import VERSIONS, summary


def collect(folder, backend):
    def read(pattern):
        return [
            json.loads(row)
            for path in sorted(folder.glob(pattern))
            for row in path.read_text().splitlines()
        ]

    return {
        "trials": read("short-?.jsonl"),
        "threshold": read("threshold-?.jsonl"),
        "isa": read("isa*.jsonl"),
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


def check(version, run, devices, shapes):
    isa = set()
    for r in run["isa"]:
        assert r["ok"] and not any(
            r[key]
            for key in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
                "scratch_ops",
            )
        )
        isa.add((r["n"], r["k"], r["width"], r["columns"], r["rows"]))
    cases = {(m, r["n"], r["k"]) for r in run["isa"] for m in r["batches"]}
    packed = shapes is not short_shapes
    if not packed:
        assert len(cases) == 597
    seen = set()
    groups = defaultdict(list)
    for r in run["trials"]:
        m, n, k = r["m"], r["n"], r["k"]
        assert r["rotation"] * n * k * 9 // 16 >= 128 * 1024**2
        assert max(*r["relative_l2"], r["delta"]) < 0.005
        assert all(
            len(r[label]) == 13 and min(r[label]) > 0
            for label in ("previous_layer", "after_layer")
        )
        w, c, rows = r["config"]
        if r["config"] != r["previous"]:
            if packed:
                rows = 8 if m <= 8 else 16
            assert m <= rows and n % c == 0 and k * rows % (32 * w) == 0
            assert (m, n, k) in cases
            seen.add((n, k, w, c, rows))
        else:
            assert r["config"] == r["previous"] and r["exact"]
        groups[m, n, k].append(r)
    assert seen <= isa and len(isa) == len(run["isa"])
    if packed:
        assert cases == shapes.eligible()
    else:
        assert {(n, k, rows) for n, k, w, c, rows in isa} == {
            (n, k, rows)
            for n in range(384, 2049, 16)
            for k in (7168, 8192)
            for rows in ((2, 4) if k == 7168 and n > 512 else (4,))
        }
    assert set(groups) == {
        (m, n, k) for n, k in shapes.SHAPES for m in shapes.batches(n, k)
    }
    for key, rows in sorted(groups.items()):
        assert (
            len({tuple(r["config"]) for r in rows})
            == len({tuple(r["previous"]) for r in rows})
            == 1
        )
        item = summary(version, key, rows, devices)
        item["width"], item["columns"], item["small_rows"] = rows[0]["config"]
        if packed:
            item["tile_rows"] = (8 if item["m"] <= 8 else 16) if item["changed"] else 0
            del item["small_rows"]
        yield item


def write_csv(name, suffix, records):
    with (HERE / f"gfx1201-vllm-{name}{suffix}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        for r in records:
            writer.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs=2, metavar=("DIR041", "DIR055"))
    parser.add_argument("--backend", type=Path)
    parser.add_argument("--packed-max", action="store_true")
    args = parser.parse_args()
    if args.packed_max:
        import packed_shapes as shapes

        name, prior, title = "packed-max", "short", "Packed BF16 maxima in fused WMMA"
    else:
        shapes = short_shapes
        name, prior, title = "short", "medium", "Two and four rows in fused WMMA"
    archive = HERE / f"gfx1201-vllm-{name}.json.gz"
    if args.data:
        if not args.backend:
            parser.error("--data requires --backend")
        runs = {v: collect(path, args.backend) for v, path in zip(VERSIONS, args.data)}
    else:
        runs = json.loads(gzip.decompress(archive.read_bytes()))
    devices = json.loads(
        gzip.decompress((HERE / "gfx1201-vllm-initial.json.gz").read_bytes())
    )["devices"]
    results = [row for v in VERSIONS for row in check(v, runs[v], devices, shapes)]
    assert runs[VERSIONS[0]]["sha256"] == runs[VERSIONS[1]]["sha256"]
    updates = {
        (row["flydsl"], row["m"], row["n"], row["k"]): row
        for row in results
        if row["changed"]
        and row["m"] in TOKENS
        and (row["n"], row["k"]) in shapes.MODELS
    }
    with (HERE / f"gfx1201-vllm-{prior}-catalog.csv").open() as f:
        catalog = list(csv.DictReader(f))
    assert len(catalog) == len(VERSIONS) * len(TOKENS) * len(PROJECTIONS)
    for r in catalog:
        key = (r["flydsl"], int(r["m"]), int(r["n"]), int(r["k"]))
        if key in updates:
            item = updates.pop(key)
            r.update(
                layer_us=item["after_us"],
                ideal_pct=item["after_ideal_pct"],
                fused_pct=item["after_fused_pct"],
                source=name,
            )
    assert not updates
    if args.packed_max:
        for v in VERSIONS:
            changed = {
                (int(r["m"]), int(r["n"]), int(r["k"]))
                for r in catalog
                if r["flydsl"] == v and r["source"] == name
            }
            assert changed == {
                (m, n, k)
                for m, n, k in shapes.eligible()
                if m in TOKENS and (n, k) in PROJECTIONS
            }
    extra = shapes.threshold_table(runs, devices) if args.packed_max else []
    if args.data:
        archive.write_bytes(
            gzip.compress(json.dumps(runs, separators=(",", ":")).encode(), mtime=0)
        )
    write_csv(name, "", results)
    write_csv(name, "-catalog", catalog)
    lines = [
        f"# R9700 · {title}",
        "",
        f"[Selector and method]({name}.md) · [All comparisons](gfx1201-vllm-{name}.csv) · [Updated catalog](gfx1201-vllm-{name}-catalog.csv) · [Raw trials](gfx1201-vllm-{name}.json.gz)",
        "",
        "Time changes are medians of paired ratios within each trial and then across four trials per shape. Each group uses the geometric mean of those ratios. Negative changes indicate faster layers.",
        "",
        "| FlyDSL | Group | Faster | Change | Worst change |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for v in VERSIONS:
        tests = [r for r in results if r["flydsl"] == v]
        for label, group in [
            (
                "Changed model shapes",
                [
                    r
                    for r in tests
                    if r["changed"] and r["m"] in TOKENS and r["projection"] != "Extra"
                ],
            ),
            ("All changed", [r for r in tests if r["changed"]]),
            ("Unchanged controls", [r for r in tests if not r["changed"]]),
        ]:
            ratios = [1 + r["paired_change_pct"] / 100 for r in group]
            lines.append(
                f"| {v} | {label} | {sum(y < 1 for y in ratios)}/{len(group)} | {(geometric_mean(ratios) - 1) * 100:+.2f}% | {(max(ratios) - 1) * 100:+.2f}% |"
            )
    lines.extend(
        [
            "",
            "## Catalog changes",
            "",
            "| FlyDSL | Projection | M | Layer µs | Change | Ideal | Fused | Faster trials |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in results:
        if r["changed"] and r["m"] in TOKENS and r["projection"] != "Extra":
            lines.append(
                f"| {r['flydsl']} | {r['projection']} | {r['m']} | {r['previous_us']:.3f} → {r['after_us']:.3f} | {r['paired_change_pct']:+.2f}% | {r['previous_ideal_pct']:.1f}% → {r['after_ideal_pct']:.1f}% | {r['previous_fused_pct']:.1f}% → {r['after_fused_pct']:.1f}% | {r['faster']}/4 |"
            )
    lines.extend(
        [
            "",
            "## Catalog coverage",
            "",
            (
                "The updated estimate carries forward unchanged entries from the [short-batch catalog](gfx1201-vllm-short-catalog.csv)."
                if args.packed_max
                else "The updated estimate carries forward unchanged entries from the [medium-batch catalog](medium-catalog.md)."
            )
            + " Each projection and token count has equal weight. The ideal reference uses hardware peaks and the fused reference uses measured bandwidth and kernel throughput.",
            "",
            "| FlyDSL | Median ideal | ≥85% ideal | Median fused | ≥85% fused |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for v in VERSIONS:
        group = [r for r in catalog if r["flydsl"] == v]

        def coverage(metric, group=group):
            pct = [float(r[metric + "_pct"]) for r in group]
            return f"{median(pct):.2f}% | {sum(x >= 85 for x in pct)}/{len(pct)}"

        lines.append(f"| {v} | {coverage('ideal')} | {coverage('fused')} |")
    lines.extend(extra)
    (HERE / f"{name}-tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
