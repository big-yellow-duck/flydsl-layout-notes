"""Validate and archive the initial run or rebuild the tables from its raw data."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import geometric_mean, median

from catalog import HERE, MAIN, PROJECTIONS, QWEN, SMALL, TOKENS

RAW = HERE / "gfx1201-vllm-initial.json.gz"
COMMIT = "10a409cac671068e54a0090070dcba89dcbcfc3d"
MODES = ("core", "layer")


def collect(folder):
    def lines(prefix):
        return [
            json.loads(line)
            for file in sorted(folder.glob(f"{prefix}-*.jsonl"))
            for line in file.read_text().splitlines()
        ]

    rows = lines("bench")
    devices = {}
    for i in sorted({str(row["shard"]) for row in rows}):
        device = json.loads((folder / f"bw-{i}.json").read_text())
        with (folder / f"probe{i}/results/compute.csv").open() as f:
            device["loops"] = list(csv.DictReader(f))
        devices[i] = device
    return {
        "vllm_commit": COMMIT,
        "model": QWEN["checkpoint"],
        "revision": QWEN["revision"],
        "devices": devices,
        "isa": lines("audit"),
        "rows": rows,
    }


def variant(r):
    return r["n"], r["k"], tuple(sorted(r["config"].items()))


def analyze(raw):
    isa = {variant(r): r for r in raw["isa"]}
    assert len(isa) == len(raw["isa"])
    assert all(
        not any(
            r[k]
            for k in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
                "scratch_ops",
            )
        )
        for r in isa.values()
    )
    rows = raw["rows"]
    assert {variant(r) for r in rows} == set(isa)
    assert len(rows) == len(PROJECTIONS) * len(TOKENS)
    assert {(r["m"], r["n"], r["k"]) for r in rows} == {
        (m, n, k) for m in TOKENS for n, k in PROJECTIONS
    }
    summaries = []
    for r in rows:
        d = raw["devices"][str(r["shard"])]
        bw = max(t["gbps"] for t in d["samples"])
        loops = {t["mode"]: float(t["tflops"]) for t in d["loops"]}
        m, n, k = r["m"], r["n"], r["k"]
        assert (
            r["rotation"] * n * k * 9 // 16 >= 128 * 2**20 and r["relative_l2"] < 0.005
        )
        audit = isa[variant(r)]
        s = {
            "projection": PROJECTIONS[n, k],
            "m": m,
            "n": n,
            "k": k,
            "shard": r["shard"],
            "vgprs": audit["vgpr_count"],
            "lds_bytes": audit["group_segment_fixed_size"],
        }
        flops = 2 * m * n * k
        for mode in MODES:
            times = r[mode]
            assert len(times) == 13 and min(times) > 0
            us = median(times)
            payload = (
                n * k * 9 // 16
                + 4
                + 2 * m * n
                + (m * (k + 4) if mode == "core" else 2 * m * k)
            )
            mem = payload / 640e3
            compute = flops / 383e6
            ideal = max(mem, compute)
            s[mode + "_us"] = us
            s[mode + "_tflops"] = flops / us / 1e6
            s[mode + "_ideal_us"] = ideal
            s[mode + "_bound"] = "compute" if compute > mem else "memory"
            s[mode + "_ideal_pct"] = 100 * ideal / us
            for label, loop in [("wmma", "wmma"), ("fused", "both")]:
                s[f"{mode}_{label}_pct"] = (
                    100 * max(payload / (bw * 1e3), flops / (loops[loop] * 1e6)) / us
                )
        s["layer_minus_core_us"] = s["layer_us"] - s["core_us"]
        s["relative_l2"] = r["relative_l2"]
        summaries.append(s)
    return sorted(
        summaries, key=lambda s: (list(PROJECTIONS).index((s["n"], s["k"])), s["m"])
    )


def tables(rows):
    lines = [
        "# R9700 initial selector results",
        "",
        "[Method and interpretation](README.md) · [All latencies and rooflines](gfx1201-vllm-initial.csv) · [Graph samples and compiled configurations](gfx1201-vllm-initial.json.gz)",
        "",
        "## Geometric means over projections",
        "",
        "The main and small sets both include the same M=1 measurements. Each percentage uses the logical bytes of its own input type. The last column counts BF16-input layers reaching 85% of the theoretical roof.",
        "",
        "| M | Cases | FP8 core / ideal | BF16 layer / ideal | Core / measured WMMA | Core / measured fused | Layer / measured fused | Layer ≥85% |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, ms in [("Main", MAIN), ("Small", SMALL), ("All", TOKENS)] + [
        (str(m), [m]) for m in TOKENS
    ]:
        subset = [r for r in rows if r["m"] in ms]
        vals = [
            geometric_mean(r[key + "_pct"] for r in subset)
            for key in [
                "core_ideal",
                "layer_ideal",
                "core_wmma",
                "core_fused",
                "layer_fused",
            ]
        ]
        lines.append(
            f"| {name} | {len(subset)} | "
            + " | ".join(f"{v:.1f}%" for v in vals)
            + f" | {sum(r['layer_ideal_pct'] >= 85 for r in subset)} |"
        )
    for group, ms in [("Main", MAIN), ("Small", SMALL)]:
        for mode, label in [("layer", "BF16 layer"), ("core", "FP8 core")]:
            lines += [
                "",
                f"## {group} · {label} as a percentage of ideal",
                "",
                "| Projection | N × K | " + " | ".join(f"M={m}" for m in ms) + " |",
                "| --- | --- |" + " ---: |" * len(ms),
            ]
            for (n, k), name in PROJECTIONS.items():
                cells = []
                for r in rows:
                    if (r["n"], r["k"]) == (n, k) and r["m"] in ms:
                        v = r[mode + "_ideal_pct"]
                        cells.append(f"**{v:.1f}**" if v >= 85 else f"{v:.1f}")
                lines.append(f"| {name} | {n} × {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    args = parser.parse_args()
    raw = (
        collect(args.folder)
        if args.folder
        else json.loads(gzip.decompress(RAW.read_bytes()))
    )
    rows = analyze(raw)
    if args.folder:
        RAW.write_bytes(
            gzip.compress(json.dumps(raw, separators=(",", ":")).encode(), mtime=0)
        )
    with (HERE / "gfx1201-vllm-initial.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}
            )
    (HERE / "tables.md").write_text(tables(rows))


if __name__ == "__main__":
    main()
