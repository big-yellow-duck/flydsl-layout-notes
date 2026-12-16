"""Rebuild the KV-A workspace comparison from captured graph samples."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import geometric_mean, median

from catalog import HERE

from mixed_search import measurements, paired

ARCHIVE = HERE / "gfx1201-vllm-reuse.json.gz"
VERSIONS = ("0.4.1", "0.5.5")


def read(folder, pattern):
    return [
        json.loads(line)
        for p in sorted(folder.glob(pattern))
        for line in p.read_text().splitlines()
    ]


def collect(folder, backend):
    runs = read(folder, "mixed-*.jsonl")
    (check,) = read(folder, "overlap.jsonl")
    return {
        "repeats": runs,
        "kv": read(folder, "pair-0.jsonl"),
        "confirm": read(folder, "confirm-1.jsonl"),
        "eager": read(folder, "eager.jsonl"),
        "overlap": check,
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


def mib(rows):
    return rows * (7168 + 4) / 2**20


def report(v, run, control, devices):
    other = {r["m"]: r for r in control["repeats"]}
    assert len(other) == 89 and len(run["repeats"]) == 179
    check = run["overlap"]
    assert (
        len(check["checks"]) == 104
        and max(r["relative_l2"] for r in check["checks"]) < 0.005
    )
    for name in ("isa", "short_isa", "tall_isa"):
        assert all(
            not check[name][field]
            for field in (
                "scratch_ops",
                "private_segment_fixed_size",
                "vgpr_spill_count",
                "sgpr_spill_count",
            )
        )
    for r in run["repeats"]:
        ref = other[r["m"]]
        assert r["rows"] == r["previous_rows"] == ref["rows"]
        r["mixed"] = ref["mixed"]
    results = list(measurements(run, devices))
    assert len(results) == len(other)
    for r in results:
        rows = other[r["m"]]["rows"]
        before = rows[0] + max(rows[1::2]) + max(rows[2::2], default=0)
        after = max(rows[::2]) + max(rows[1::2])
        assert after <= before and (after < before) == (len(rows) > 2)
        r.update(previous_workspace_mib=mib(before), workspace_mib=mib(after))
    return results


def summary(v, results, changed):
    group = [
        r
        for r in results
        if (r["workspace_mib"] < r["previous_workspace_mib"]) == changed
    ]
    ratios = [1 + r["paired_change_pct"] / 100 for r in group]
    label = "Reused" if changed else "Two chunks"
    return f"| {v} | {label} | {sum(x < 1 for x in ratios)}/{len(group)} | {geometric_mean(ratios) - 1:+.2%} | {max(ratios) - 1:+.2%} | {max(r['previous_workspace_mib'] for r in group):.2f} → {max(r['workspace_mib'] for r in group):.2f} |"


def compare(v, run, reference, devices):
    """Use GPU 0 as in the original 19-projection comparison."""
    prior = {r["m"]: r for r in reference["rows"] if (r["n"], r["k"]) == (576, 7168)}
    assert len(prior) == len(run["kv"]) == len({r["m"] for r in run["kv"]}) == 21
    gpu = devices["0"]
    bw = max(t["gbps"] for t in gpu["samples"])
    rate = next(float(t["tflops"]) for t in gpu["loops"] if t["mode"] == "both")
    for r in run["kv"]:
        m, n, k = r["m"], r["n"], r["k"]
        assert all(
            r[key] == prior[m][key]
            for key in (
                "seed",
                "rotation",
                "shard",
                "n",
                "k",
                "overlap_rows",
                "config",
                "width",
                "columns",
            )
        )
        assert r["shard"] == 0 and len(r["after_layer"]) == 13
        assert (
            r["relative_l2"]["after"]
            == r["relative_l2"]["previous"]
            == prior[m]["relative_l2"]["after"]
        )
        if m < 2048:
            continue
        before, after = r["previous_layer"], r["after_layer"]
        payload = n * k * 9 // 16 + 4 + 2 * m * (n + k)
        flops = 2 * m * n * k
        fused = max(payload / (bw * 1e3), flops / (rate * 1e6))
        ideal = max(payload / 640e3, flops / 383e6)
        yield f"| {v} | {m} | {median(before):.2f} → {median(after):.2f} | {paired(after, before) - 1:+.2%} | {paired(after, r['before_layer']) - 1:+.2%} | {ideal / median(after):.1%} | {fused / median(before):.1%} → {fused / median(after):.1%} |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs=2, metavar=("FLY041", "FLY055"))
    parser.add_argument("--backend", type=Path)
    args = parser.parse_args()
    if args.data:
        if not args.backend:
            parser.error("Supply --backend with --data")
        runs = {
            v: collect(p, args.backend)
            for v, p in zip(VERSIONS, args.data, strict=True)
        }
        raw = gzip.compress(json.dumps(runs, separators=(",", ":")).encode(), mtime=0)
    else:
        raw = ARCHIVE.read_bytes()
    runs = json.loads(gzip.decompress(raw))
    with gzip.open(HERE / "gfx1201-vllm-initial.json.gz") as f:
        devices = json.load(f)["devices"]
    with gzip.open(HERE / "gfx1201-vllm-mixed-search.json.gz") as f:
        control = json.load(f)
    with gzip.open(HERE / "gfx1201-vllm-mixed.json.gz") as f:
        catalog = json.load(f)
    assert runs[VERSIONS[0]]["sha256"] == runs[VERSIONS[1]]["sha256"]
    lines = [
        "# R9700 · Reusing KV-A activation storage",
        "",
        "[Method and conclusions](reuse.md) · [All 89 sizes](gfx1201-vllm-reuse.csv) · [Samples and ISA metadata](gfx1201-vllm-reuse.json.gz)",
        "",
        "Each graph comparison pairs the two-buffer path with the eight-wave selector using a separate initial buffer. Negative changes mean lower time. The workspace columns count the temporary FP8 activations and token scales. Peak allocation also includes the BF16 output and allocator rounding.",
        "",
        "| FlyDSL | Storage | Faster / tested | Geomean time change | Worst change | Max workspace MiB |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    output = []
    selected = []
    for v, run in runs.items():
        for name, sha in run["sha256"].items():
            assert (sha == catalog[v]["sha256"][name]) == (
                name != "rdna4/activation.py"
            )
        for name in ("isa", "short_isa", "tall_isa"):
            assert run["overlap"][name] == catalog[v]["overlap"][0][name]
        rows = report(v, run, control[v], devices)
        lines.extend(summary(v, rows, x) for x in (True, False))
        output.extend(
            {
                "flydsl": v,
                **{k: round(x, 6) if isinstance(x, float) else x for k, x in r.items()},
            }
            for r in rows
        )
        assert len(run["eager"]) == 7
        for row in run["eager"]:
            m = row["m"]
            r = next(r for r in rows if r["m"] == m)
            assert len(row["previous"]) == 11 and row["rotation"] == 58
            change = paired(row["after"], row["previous"]) - 1
            selected.append(
                f"| {v} | {m} | {r['trials']} | {r['previous_us']:.2f} → {r['after_us']:.2f} | {r['paired_change_pct']:+.2f}% | {change:+.2%} | {r['previous_peak_bytes'] / 2**20:.2f} → {r['after_peak_bytes'] / 2**20:.2f} | {r['ideal_pct']:.1f}% | {r['fused_pct']:.1f}% |"
            )
    lines.extend(
        [
            "",
            "## Graph and eager times",
            "",
            "| FlyDSL | M | Trials | Graph µs | Paired graph change | Eager change | Peak allocated MiB | Ideal | Fused |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *selected,
        ]
    )
    lines.extend(
        [
            "",
            "## Combined change against the four-wave selector",
            "",
            "The 21 catalog sizes for this projection were rerun on GPU 0. Three sizes take the overlap path. These comparisons include both the eight-wave schedule and buffer reuse. All changes use median paired graph ratios.",
            "",
            "| FlyDSL | M | Graph µs | Change vs four waves | Change vs draft | Ideal | Fused |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for v, run in runs.items():
        lines.extend(compare(v, run, catalog[v], devices))
    lines.extend(
        [
            "",
            "## Additional workspace trials",
            "",
            "Six new inputs for each size on GPU 1. These results are separate from the 89-size comparison.",
            "",
            "| FlyDSL | M | Faster / trials | Median paired change |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for v, run in runs.items():
        for m in (4096, 4608, 8192, 8193):
            rows = [r for r in run["confirm"] if r["m"] == m]
            assert len(rows) == 6 and sum(r["reverse"] for r in rows) == 3
            ratios = [paired(r["after"], r["previous"]) for r in rows]
            lines.append(
                f"| {v} | {m} | {sum(x < 1 for x in ratios)}/6 | {median(ratios) - 1:+.2%} |"
            )
    if args.data:
        ARCHIVE.write_bytes(raw)
    (HERE / "reuse-tables.md").write_text("\n".join(lines) + "\n")
    with (HERE / "gfx1201-vllm-reuse.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
