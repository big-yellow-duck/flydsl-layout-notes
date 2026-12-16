"""Check the paired selector timings and generate per-shape results."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import geometric_mean, median

from catalog import HERE, MAIN, PROJECTIONS, SMALL, TOKENS
from report import MODES, RAW, analyze

OUTPUT = HERE / "gfx1201-vllm-tuned.json.gz"


def collect(folder, config):
    def lines(pattern):
        return [
            json.loads(line)
            for f in sorted(folder.glob(pattern))
            for line in f.read_text().splitlines()
        ]

    return {
        "selector_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "rows": lines("pair-*.jsonl"),
        "isa": lines("audit-*.jsonl"),
    }


def summarize(run, initial):
    configs = {(r["m"], r["n"], r["k"]): r["config"] for r in initial["rows"]}
    pairs = {}
    for side in ("before", "after"):
        rows = []
        for r in run["rows"]:
            coords = r["m"], r["n"], r["k"]
            assert max(r["relative_l2"].values()) < 0.005
            rows.append(
                dict(
                    r,
                    config=configs[coords] if side == "before" else r["config"],
                    relative_l2=r["relative_l2"][side],
                    **{mode: r[side + "_" + mode] for mode in MODES},
                )
            )
        pairs[side] = analyze(
            {
                "devices": initial["devices"],
                "rows": rows,
                "isa": initial["isa"] if side == "before" else run["isa"],
            }
        )
    samples = {(r["m"], r["n"], r["k"]): r for r in run["rows"]}
    result = []
    for before, after in zip(pairs["before"], pairs["after"], strict=True):
        key = after["m"], after["n"], after["k"]
        r = samples[key]
        row = {
            k: after[k]
            for k in [
                "projection",
                "m",
                "n",
                "k",
                "shard",
                "vgprs",
                "lds_bytes",
                "relative_l2",
            ]
        }
        row["changed"] = configs[key] != r["config"]
        for mode in MODES:
            row[f"{mode}_before_us"] = before[f"{mode}_us"]
            row[f"{mode}_after_us"] = after[f"{mode}_us"]
            row[f"{mode}_ratio"] = median(
                b / a
                for a, b in zip(r["before_" + mode], r["after_" + mode], strict=True)
            )
            for suffix in ("tflops", "ideal_us", "ideal_pct", "fused_pct"):
                row[f"{mode}_{suffix}"] = after[f"{mode}_{suffix}"]
            row[f"{mode}_before_fused_pct"] = before[f"{mode}_fused_pct"]
        result.append(row)
    return result


def table(rows):
    out = [
        "# R9700 · Paired selector timings",
        "",
        "[Benchmark method](README.md) · [Per-case CSV](gfx1201-vllm-tuned.csv) · [Paired samples and ISA audits](gfx1201-vllm-tuned.json.gz)",
        "",
        "Each change is the geometric mean of paired latency ratios, expressed as a percentage. Negative values mean a faster tuned selector. Roof percentages are medians over cases. The 85% counts use the measured fused reference.",
        "",
    ]
    for mode, label in [("layer", "BF16-input layer"), ("core", "Prepared FP8 core")]:
        out += [
            f"## {label}",
            "",
            "| M | Cases | Time change | Tuned / ideal | Draft / fused | Tuned / fused | ≥85% before | ≥85% after |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, ms in [("All", TOKENS), ("Main", MAIN), ("Small", SMALL)] + [
            (str(m), [m]) for m in TOKENS
        ]:
            sub = [r for r in rows if r["m"] in ms]
            change = 100 * (geometric_mean(r[f"{mode}_ratio"] for r in sub) - 1)
            vals = [
                median(r[f"{mode}_{key}_pct"] for r in sub)
                for key in ("ideal", "before_fused", "fused")
            ]
            counts = [
                sum(r[f"{mode}_{key}_pct"] >= 85 for r in sub)
                for key in ("before_fused", "fused")
            ]
            out.append(
                f"| {name} | {len(sub)} | {change:+.1f}% | {vals[0]:.1f}% | {vals[1]:.1f}% | {vals[2]:.1f}% | {counts[0]} | {counts[1]} |"
            )
        out += [""]
    out += [
        "## BF16-input time by model",
        "",
        "Each cell gives draft → tuned microseconds.",
        "",
        "| Projection | N × K | " + " | ".join(f"M={m}" for m in MAIN) + " |",
        "| --- | --- |" + " ---: |" * len(MAIN),
    ]
    for (n, k), name in PROJECTIONS.items():
        cells = [
            f"{r['layer_before_us']:.2f} → {r['layer_after_us']:.2f}"
            for r in rows
            if r["n"] == n and r["k"] == k and r["m"] in MAIN
        ]
        out.append(f"| {name} | {n} × {k} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, nargs=2, metavar=("FLYDSL_041", "FLYDSL_055")
    )
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    initial = json.loads(gzip.decompress(RAW.read_bytes()))
    if args.data:
        if not args.config:
            parser.error("--config is required with --data")
        runs = {
            version: collect(path, args.config)
            for version, path in zip(("0.4.1", "0.5.5"), args.data, strict=True)
        }
    else:
        runs = json.loads(gzip.decompress(OUTPUT.read_bytes()))
    tables = {v: summarize(raw, initial) for v, raw in runs.items()}
    assert runs["0.4.1"]["selector_sha256"] == runs["0.5.5"]["selector_sha256"]

    def schedules(run):
        return {(r["m"], r["n"], r["k"]): r["config"] for r in run["rows"]}

    assert schedules(runs["0.4.1"]) == schedules(runs["0.5.5"])
    if args.data:
        OUTPUT.write_bytes(
            gzip.compress(json.dumps(runs, separators=(",", ":")).encode(), mtime=0)
        )
    with (HERE / "gfx1201-vllm-tuned.csv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=["flydsl", *tables["0.4.1"][0]], lineterminator="\n"
        )
        writer.writeheader()
        for version, rows in tables.items():
            for row in rows:
                writer.writerow(
                    dict(
                        flydsl=version,
                        **{
                            k: round(v, 6) if isinstance(v, float) else v
                            for k, v in row.items()
                        },
                    )
                )
    (HERE / "tuned.md").write_text(table(tables["0.4.1"]))


if __name__ == "__main__":
    main()
