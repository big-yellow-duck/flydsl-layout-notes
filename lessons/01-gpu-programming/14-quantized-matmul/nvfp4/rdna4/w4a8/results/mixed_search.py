"""Report KV-A prefill search, captured layer repeats and eager measurements."""

import csv
import gzip
import json
from collections import defaultdict
from statistics import geometric_mean, median

from catalog import HERE

N, K = 576, 7168
SCREENS = {
    "a": "Multiple rows per conversion group",
    "b": "Eight and sixteen waves",
    "c": "Other heights at four waves",
    "d": "LDS staging and traversal",
    "e": "Isolate mixed stage",
    "f": "Isolate final WMMA",
    "g": "Chunk sizes",
    "h": "Conversion vectors and cache",
    "i": "Grid boundaries",
    "j": "Partial tiles",
    "k": "Full rotations",
}


def paired(after, previous):
    assert len(after) == len(previous) and min(after + previous) > 0
    return median(a / b for a, b in zip(after, previous, strict=True))


def trials(batch):
    controls = {}
    for r in batch["rows"]:
        gpu = r["gpu"]
        if not r["opt"]:
            controls[gpu] = r
            continue
        control = controls[gpu]
        assert len(r["times"]) == 9
        assert all(r[k] == control[k] for k in ("m", "rotation", "seed"))
        yield paired(r["times"], control["times"])


def measurements(run, devices):
    groups = defaultdict(list)
    for r in run["repeats"]:
        m = r["m"]
        assert (r["n"], r["k"]) == (N, K)
        assert sum(r["rows"]) == sum(r["previous_rows"]) == m
        assert r["rotation"] == 58 and len(r["after"]) == 11
        cfg = r["mixed"]
        assert all(n % cfg["group_tile_m"] == 0 for n in r["rows"][:-1])
        assert min(r["rows"]) > 0 and cfg["group_tile_m"] in (128, 256)
        groups[m].append(r)
    for m, rows in sorted(groups.items()):
        first = rows[0]
        cfg = first["mixed"]
        assert len(rows) in (1, 4)
        assert len({(r["gpu"], r["reverse"]) for r in rows}) == len(rows)
        assert all(
            r[key] == first[key]
            for r in rows
            for key in ("mixed", "rows", "previous_rows")
        )
        ratios, ideal, previous, new, gaps = [], [], [], [], []
        payload = N * K * 9 // 16 + 4 + 2 * m * (N + K)
        flops = 2 * m * N * K
        for r in rows:
            gpu = devices[str(r["gpu"])]
            bw = max(t["gbps"] for t in gpu["samples"])
            throughput = next(
                float(t["tflops"]) for t in gpu["loops"] if t["mode"] == "both"
            )
            fused = max(payload / (bw * 1e3), flops / (throughput * 1e6))
            before, after = median(r["previous"]), median(r["after"])
            ratios.append(paired(r["after"], r["previous"]))
            ideal.append(100 * max(payload / 640e3, flops / 383e6) / after)
            previous.append(100 * fused / before)
            new.append(100 * fused / after)
            gaps.append(max(0, after - fused / 0.85))
        yield {
            "m": m,
            "trials": len(rows),
            "mixed_threads": 32 * cfg["waves_per_group_m"] * cfg["waves_per_group_n"],
            "row_traversal": cfg["traversal_group_m"],
            "previous_chunks": "+".join(map(str, first["previous_rows"])),
            "new_chunks": "+".join(map(str, first["rows"])),
            "previous_us": median(median(t["previous"]) for t in rows),
            "after_us": median(median(t["after"]) for t in rows),
            "paired_change_pct": 100 * (median(ratios) - 1),
            "worst_trial_pct": 100 * (max(ratios) - 1),
            "ideal_pct": median(ideal),
            "previous_fused_pct": median(previous),
            "fused_pct": median(new),
            "us_to_85_fused": median(gaps),
            "previous_peak_bytes": median(t["peak_bytes"][0] for t in rows),
            "after_peak_bytes": median(t["peak_bytes"][1] for t in rows),
        }


def main():
    with gzip.open(HERE / "gfx1201-vllm-mixed-search.json.gz") as f:
        runs = json.load(f)
    with gzip.open(HERE / "gfx1201-vllm-initial.json.gz") as f:
        devices = json.load(f)["devices"]
    lines = [
        "# R9700 · KV-A mixed workgroup trials",
        "",
        "[Selector report](mixed.md) · [Individual sizes and chunks](gfx1201-vllm-mixed-trials.csv) · [Samples and compiler metadata](gfx1201-vllm-mixed-search.json.gz)",
        "",
        "Each comparison uses the median of nine paired HIP graph time ratios against the preceding selector. Negative values mean less time. The later sweeps reuse audited builds. Screens d and f also change the final WMMA load path.",
        "",
        "| FlyDSL | Sweep | Builds | Rejected | Faster / timed | Geomean time change |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    output = []
    for v, run in runs.items():
        for name, batch in run["screens"].items():
            builds = batch["builds"]
            ratios = list(trials(batch))
            lines.append(
                f"| {v} | {name} · {SCREENS[name]} | {len(builds)} | {sum(not b['ok'] for b in builds)} | {sum(x < 1 for x in ratios)}/{len(ratios)} | {geometric_mean(ratios) - 1:+.2%} |"
            )
    for v, run in runs.items():
        lines += [
            "",
            f"## FlyDSL {v} · Independent repeats",
            "",
            "Four trials cover both capture orders on both GPUs. Sizes with one trial use one card and capture order. Each trial uses the full rotation of 58 weight copies. The worst trial column shows the largest change among trials for that size.",
            "",
            "| M | Mixed threads | Trials | Previous µs | New µs | Time change | Worst trial | Ideal | Fused, previous → new |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in measurements(run, devices):
            output.append(
                {
                    "flydsl": v,
                    **{
                        k: round(x, 5) if isinstance(x, float) else x
                        for k, x in r.items()
                    },
                }
            )
            lines.append(
                f"| {r['m']} | {r['mixed_threads']} | {r['trials']} | {r['previous_us']:.2f} | {r['after_us']:.2f} | {r['paired_change_pct']:+.2f}% | {r['worst_trial_pct']:+.2f}% | {r['ideal_pct']:.1f}% | {r['previous_fused_pct']:.1f}% → {r['fused_pct']:.1f}% |"
            )
    lines += [
        "",
        "## Eager execution on GPU 1",
        "",
        "Synchronized wall time per layer, including the host cost of launching each kernel.",
        "",
        "| FlyDSL | M | Previous µs | New µs | Paired change |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for v, run in runs.items():
        for r in run["eager"]:
            a, b = r["after"], r["previous"]
            assert len(a) == len(b) == 11 and r["rotation"] == 58
            lines.append(
                f"| {v} | {r['m']} | {median(b):.2f} | {median(a):.2f} | {paired(a, b) - 1:+.2%} |"
            )
    with (HERE / "gfx1201-vllm-mixed-trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    (HERE / "mixed-trials.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
