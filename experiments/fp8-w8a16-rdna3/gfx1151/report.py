"""Archive paired HIP event samples and summarize useful projection work."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import geometric_mean, median

from fetch import HERE, MODELS
from workload import (
    BW,
    CASES,
    CONTROLS,
    MS,
    PEAK_BW,
    PEAK_TF,
    PREFILLS,
    RESULTS,
    TF,
    digest,
    roof,
    rows_for,
    trial_rows,
    work,
)

ARCHIVE = RESULTS / "paired.json.gz"


def wmma_tflops():
    """One additional compute comparison, independent of candidate selection."""
    data = json.loads((RESULTS / "wmma.json").read_text())
    assert data["source"] == digest(HERE / "wmma_rate.py")
    assert data["device"]["arch"].split(":")[0] == "gfx1151"
    rates = []
    for row in data["samples"]:
        assert row["max_abs_error"] < 0.5 and len(row["us"]) == 13
        work = 32 * row["height"] * row["width"] * row["waves"] * row["steps"]
        rate = work / median(row["us"]) / 1e6
        assert math.isclose(rate, row["tflops"])
        rates.append(rate)
    return max(rates)


def write_archive(path, runs):
    docs = []
    for folder in runs:
        meta = json.loads((folder / "meta.json").read_text())
        assert not meta["quick"]
        expected = {
            (key, m) for key in CASES for m in trial_rows(key, meta["observations"])
        }
        rows = [json.loads(p.read_text()) for p in sorted(folder.glob("*.*.*.json"))]
        assert all(set(r["samples_us"]) == {*CONTROLS, "tuned"} for r in rows)
        keys = {(r["key"], r["m"]) for r in rows}
        assert len(keys) == len(rows)
        assert keys == expected, keys ^ expected
        if docs:
            for field in (
                "sources",
                "prior_policy",
                "kernel",
                "harness",
                "verification",
                "models",
                "calibration",
                "device",
                "hashes",
                "workload",
                "observations",
            ):
                assert meta[field] == docs[0]["meta"][field]
        docs.append({"meta": meta, "rows": rows})
    assert len({d["meta"]["seed"] for d in docs}) == len(docs)
    data = json.dumps(docs, separators=(",", ":"), sort_keys=True).encode()
    path.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))


def summarize(docs):
    wmma = wmma_tflops()
    for d in docs:
        meta = d["meta"]
        assert meta["sources"] == {
            **{name: digest(file) for name, file in CONTROLS.items()},
            "tuned": digest(HERE.parent / "adaptive/gfx1151.py"),
        }
        assert meta["prior_policy"] == {
            name: digest(HERE.parent / "adaptive" / name)
            for name in ("once.py", "grouped.py")
        }
        assert meta["kernel"] == digest(HERE.parent / "adaptive/adaptive.py")
        assert meta["workload"] == digest(HERE / "workload.py")
        assert meta["models"] == digest(HERE / "models.json")
        assert meta["harness"] == digest(HERE / "bench.py")
        assert meta["verification"] == digest(HERE / "verify_reductions.py")
        assert meta["calibration"] == digest(RESULTS / "calibration.json")
        assert meta["hashes"] == digest(HERE / "hashes.json")
    tables = [{(r["key"], r["m"]): r for r in d["rows"]} for d in docs]
    observations = docs[0]["meta"]["observations"]
    assert all(
        set(t) == {(key, m) for key in CASES for m in trial_rows(key, observations)}
        for t in tables
    )
    for key, case in CASES.items():
        model, projection = key.split(".")
        n, k = case["n"], case["k"]
        ms = sorted(m for name, m in tables[0] if name == key)
        expected = trial_rows(key, observations)
        assert ms == expected, (key, ms, expected)
        for m in ms:
            recs = [t[key, m] for t in tables]
            f = recs[0]
            assert all(
                r["configs"] == f["configs"] and r["layouts"] == f["layouts"]
                for r in recs
            )
            assert all((r["n"], r["k"]) == (n, k) for r in recs)
            scale_count = 1 if case["scalar"] else n
            assert all(r["scales"] == scale_count for r in recs)
            byte_count, flops = work(m, n, k, scale_count)
            peak = roof(m, n, k, scale_count, bandwidth=PEAK_BW, compute=PEAK_TF)
            register = roof(m, n, k, scale_count, compute=wmma)
            for d, r in zip(docs, recs, strict=True):
                assert set(r["check"]) == set(r["samples_us"]) == {*CONTROLS, "tuned"}
                assert set(r["audits"]) == {
                    tag for tag, ratio in r["check"].items() if ratio > 1
                }
                assert all(math.isfinite(v) for v in r["check"].values())
                assert r["check"]["tuned"] <= 1, (key, m, r["audits"]["tuned"])
                for detail in r["audits"].values():
                    assert detail["flagged"] == detail["matched"] > 0
                    assert detail["checked"] == n * (m + (r["count"] - 1) * min(5, m))
                for samples in r["samples_us"].values():
                    assert len(samples) == d["meta"]["rounds"] and all(
                        x > 0 and math.isfinite(x) for x in samples
                    )

            mem_us = byte_count / (BW * 1e3)
            math_us = flops / (TF * 1e6)
            ideal = max(mem_us, math_us)
            assert all(math.isclose(r["roof_us"], ideal) for r in recs)
            error = max(max(r["check"].values()) for r in recs)
            baseline = [median(r["samples_us"]["base"]) for r in recs]
            tuned = [median(r["samples_us"]["tuned"]) for r in recs]
            lesson, shared = (
                median(median(r["samples_us"][tag]) for r in recs)
                for tag in ("lesson", "shared")
            )
            old = median(baseline)
            new = median(tuned)
            yield {
                "key": key,
                "checkpoint": MODELS[model]["model"],
                "projection": projection,
                "layers": case["layers"],
                "on_grid": m in MS,
                "eval_steps": observations.get(model, {})
                .get("flydsl", {})
                .get(str(m), 0),
                "torch_eval_steps": observations.get(model, {})
                .get("torch", {})
                .get(str(m), 0),
                "m": m,
                "n": n,
                "k": k,
                "scales": scale_count,
                "bound": "memory" if mem_us >= math_us else "compute",
                "roof_us": ideal,
                "base_us": old,
                "tuned_us": new,
                "base_pct": 100 * ideal / old,
                "tuned_pct": 100 * ideal / new,
                "lesson_us": lesson,
                "lesson_pct": 100 * ideal / lesson,
                "vs_lesson": lesson / new,
                "shared_us": shared,
                "shared_pct": 100 * ideal / shared,
                "vs_shared": shared / new,
                "peak_us": peak,
                "base_peak_pct": 100 * peak / old,
                "tuned_peak_pct": 100 * peak / new,
                "wmma_us": register,
                "base_wmma_pct": 100 * register / old,
                "tuned_wmma_pct": 100 * register / new,
                "ideal_bytes": byte_count,
                "useful_flops": flops,
                "base_gbps": byte_count / (old * 1e3),
                "base_tflops": flops / (old * 1e6),
                "low_speedup": min(a / c for a, c in zip(baseline, tuned, strict=True)),
                "high_speedup": max(
                    a / c for a, c in zip(baseline, tuned, strict=True)
                ),
                "speedup": old / new,
                "tuned_gbps": byte_count / (new * 1e3),
                "tuned_tflops": flops / (new * 1e6),
                "low_pct": 100 * ideal / max(tuned),
                "high_pct": 100 * ideal / min(tuned),
                "wins": sum(a > c for a, c in zip(baseline, tuned, strict=True)),
                "worst_normalized_error": error,
                **{
                    tag + "_fp32_misses": sum(
                        r["audits"].get(tag, {}).get("flagged", 0) for r in recs
                    )
                    for tag in (*CONTROLS, "tuned")
                },
                "base_layout": f["layouts"]["base"],
                "base_tile": label(f["configs"]["base"]),
                "layout": f["layouts"]["tuned"],
                "tile": label(f["configs"]["tuned"]),
            }


def label(t):
    s = f"{t['block_m']}x{t['block_n']}x{t['stage_k']}"
    if t["dot"]:
        return "dot " + s
    return " ".join(
        filter(
            None,
            [
                t.get("operand_path", "shared"),
                s,
                f"{t['waves_m']}x{t['waves_n']} waves",
                f"split {t['split_k']}" if t["split_k"] > 1 else "",
                f"group {t['group_m']}" if t["group_m"] > 1 else "",
                f"stagger {t['stagger_k']}" if t["stagger_k"] else "",
                f"LDS {t['lds_mode']}"
                if t.get("lds_mode", "swizzle") not in ("none", "swizzle")
                else "",
                f"{t['lds_buffer_stages']} buffers"
                if t["lds_buffer_stages"] > 1
                else "",
                "overlap" if t["overlap"] else "",
                f"partial K {t['accumulation_k']}"
                if t.get("accumulation_k", 0)
                else "",
                f"unroll {t['k_unroll']}" if t.get("k_unroll", 1) > 1 else "",
                t["decode_order"] if t.get("decode_order", "even") != "even" else "",
                f"prefetch {t['prefetch']}"
                if t.get("prefetch", "none") != "none"
                else "",
                f"weight cache {t['right_cache_modifier']}"
                if t.get("right_cache_modifier", 0)
                else "",
                f"{t['edge_m']}x{t['edge_n']} from column {t['edge_start']}"
                if t.get("edge_start", 0)
                else "",
            ],
        )
    )


def csv_report(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: format(v, ".6f") if isinstance(v, float) else v
                    for k, v in r.items()
                }
            )


def total(rows, k):
    return sum(r[k] * r["layers"] for r in rows)


def passes(rows, observations=None):
    """Estimate time for one pass over the measured dense W8A16 layers."""
    groups = {(r["key"], r["m"]): r for r in rows}
    for model, spec in MODELS.items():
        names = [model + "." + case for case in spec["cases"]]
        for m in trial_rows(names[0], observations):
            group = [groups[name, m] for name in names]
            before = total(group, "base_us")
            after = total(group, "tuned_us")
            ideal = total(group, "roof_us")
            peak = total(group, "peak_us")
            register = total(group, "wmma_us")
            yield {
                "model": model,
                "m": m,
                "calls": sum(r["layers"] for r in group),
                "eval_steps": group[0]["eval_steps"],
                "torch_eval_steps": group[0]["torch_eval_steps"],
                "base_ms": before / 1000,
                "tuned_ms": after / 1000,
                "roof_ms": ideal / 1000,
                "base_pct": 100 * ideal / before,
                "tuned_pct": 100 * ideal / after,
                "base_peak_pct": 100 * peak / before,
                "tuned_peak_pct": 100 * peak / after,
                "base_wmma_pct": 100 * register / before,
                "tuned_wmma_pct": 100 * register / after,
                "speedup": before / after,
                "useful_tflops": total(group, "useful_flops") / (after * 1e6),
                "useful_gbps": total(group, "ideal_bytes") / (after * 1e3),
            }


def counts(name, rows):
    old = [r["base_pct"] for r in rows]
    new = [r["tuned_pct"] for r in rows]
    speed = geometric_mean(r["speedup"] for r in rows)
    geomean = geometric_mean(new)
    meet = lambda arr: sum(p >= 85 for p in arr)
    return f"| {name} | {len(rows)} | {meet(old)} | {meet(new)} | {sum(85 <= p <= 95 for p in new)} | {sum(p > 95 for p in new)} | {geometric_mean(old):.1f}% | {geomean:.1f}% | {min(new):.1f}% | {speed:.3f}× |"


def coverage(rows):
    """Count each M, N, K once and separate the two parts of the roofline."""
    groups = {}
    for r in rows:
        groups.setdefault((r["m"], r["n"], r["k"]), []).append(r)
    before, after = (
        sum(all(r[field] >= 85 for r in variants) for variants in groups.values())
        for field in ("base_pct", "tuned_pct")
    )
    yield (
        f"There are **{len(groups)} unique (M, N, K) triples**. Requiring every checkpoint "
        f"at a given triple to reach 85%, {before} qualified before tuning and {after} after."
    )
    yield ""
    yield "### Bandwidth and compute"
    yield ""
    yield (
        "The longer of the two ideal times sets the limit for each case. "
        "Rates are geometric means over the common grid. "
        "Useful bandwidth counts each operand once. The counters in [traffic.csv](traffic.csv) "
        "measure actual transfers separately."
    )
    yield ""
    yield "| Limit | Cases | Before | After | Before ≥85% | After ≥85% | Before rate | After rate |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for bound, rate, unit in (
        ("memory", "gbps", "GB/s"),
        ("compute", "tflops", "TFLOP/s"),
    ):
        group = [r for r in rows if r["bound"] == bound]
        cells = [bound.capitalize(), str(len(group))]
        for field in ("base_pct", "tuned_pct"):
            cells.append(f"{geometric_mean(r[field] for r in group):.1f}%")
        for field in ("base_pct", "tuned_pct"):
            cells.append(str(sum(r[field] >= 85 for r in group)))
        for field in ("base_" + rate, "tuned_" + rate):
            cells.append(f"{geometric_mean(r[field] for r in group):.2f} {unit}")
        yield "| " + " | ".join(cells) + " |"


def repeatability(docs):
    device = docs[0]["meta"]["device"]
    yield "## Repeatability"
    yield ""
    yield (
        f"{device['gpu']} · {device['arch']} · PyTorch {device['torch']} · HIP {device['hip']} · FlyDSL {device['flydsl']}. "
        "Each seed shuffles the launch order and changes the BF16 inputs. "
        "The percentages are geometric means over the common grid. Temperature "
        "samples come from amdgpu before each round and after its last replay."
    )
    yield ""
    yield "| Seed | Rounds | Before | After | ≥85% after | Median °C | Max °C |"
    yield "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for doc in docs:
        meta = doc["meta"]
        grid = [r for r in doc["rows"] if r["m"] in MS]
        scores = [
            [100 * r["roof_us"] / median(r["samples_us"][tag]) for r in grid]
            for tag in ("base", "tuned")
        ]
        temps = [
            t["temp1_input"] / 1000
            for r in grid
            for t in r["telemetry"]
            if "temp1_input" in t
        ]
        thermal = f"{median(temps):.1f} | {max(temps):.1f}" if temps else "— | —"
        old, new = scores
        yield (
            f"| {meta['seed']} | {meta['rounds']} | {geometric_mean(old):.1f}% | "
            f"{geometric_mean(new):.1f}% | {sum(v >= 85 for v in new)}/{len(grid)} | {thermal} |"
        )
    yield ""


def accuracy(docs):
    records = [r for doc in docs for r in doc["rows"]]
    count = sum(r["n"] * (r["m"] + (r["count"] - 1) * min(5, r["m"])) for r in records)
    yield "## Numerical checks"
    yield ""
    yield (
        f"Each selector produced {count:,} checked values across all runs and sizes. "
        "The FP32 tolerance is `0.0001 + 0.004 * abs(reference)`. "
        "A ratio above one exceeds the tolerance. For every such value we repeated "
        "the dot product in FP64 and used an [independent Triton implementation](../verify_reductions.py) "
        "to check the exact reduction order on decoded, row-major inputs. The FP64 "
        "column counts how many of the FP32 misses also missed against FP64. "
        "Agreement with Triton explains rounding differences. All misses still count."
    )
    yield ""
    yield "| Selector | Worst ratio | FP32 misses | Also outside FP64 tolerance | Exact Triton matches | Affected projections |"
    yield "| --- | ---: | ---: | ---: | ---: | --- |"
    for tag, label in [
        ("lesson", "Lesson 03"),
        ("shared", "Fixed panel"),
        ("base", "Adaptive repack"),
        ("tuned", "Tuned"),
    ]:
        audits = [r["audits"][tag] for r in records if tag in r["audits"]]
        keys = sorted({r["key"] for r in records if tag in r["audits"]})
        worst = max(r["check"][tag] for r in records)
        misses = sum(d["flagged"] for d in audits)
        fp64 = sum(d["outside_fp64"] for d in audits)
        matches = sum(d["matched"] for d in audits)
        yield f"| {label} | {worst:.4f} | {misses:,} | {fp64:,} | {matches:,} | {', '.join(keys) or '—'} |"
    yield ""
    path = RESULTS / "checks.json"
    if not path.is_file():
        return
    probes = json.loads(path.read_text())
    meta = docs[0]["meta"]
    assert probes["device"] == meta["device"]
    assert probes["selector"] == meta["sources"]["tuned"]
    assert probes["kernel"] == meta["kernel"]
    assert probes["harness"] == digest(HERE / "check_selector.py")
    assert probes["profiles"] == digest(RESULTS / "candidates.json.gz")
    shapes = {(c["n"], c["k"]) for c in CASES.values()}
    checked = probes["checked"]
    assert len(checked) == len(shapes)
    assert {(r["n"], r["k"]) for r in checked} == shapes
    sizes = probes["ms"]
    assert sizes == sorted(set(sizes)) and sizes[0] == 1 and sizes[-1] == max(MS)
    assert all(r["one_hot_elements"] >= 2 * r["n"] * sum(sizes) for r in checked)
    elements = sum(r["one_hot_elements"] for r in checked)
    graphs = sum(r["graphs"] for r in checked)
    yield (
        f"The [one-hot tests](checks.json) checked {elements:,} outputs exactly "
        f"across {len(shapes)} weight shapes and {len(sizes)} row counts per shape, "
        "with scalar and channel scales. The [test harness](../check_selector.py) "
        f"also replayed {graphs:,} dense graphs {probes['replays_per_graph']} times "
        "each, checking bitwise repeatability and untouched rows around the output."
    )
    yield ""


def make_report(measurements, docs):
    observations = docs[0]["meta"]["observations"]
    rows = [r for r in measurements if r["m"] in rows_for(r["key"])]
    core = [r for r in rows if r["m"] in MS]
    ms = sorted({r["m"] for r in rows})
    lines = [
        "# Results for gfx1151",
        "",
        (
            f"Each value is the median of {len(docs)} independent run medians. "
            f"The fixed measured ceilings are {BW:.2f} GB/s and {TF:.2f} BF16 TFLOP/s. "
            "The 20-row-count grid covers every projection. The separate 33-row measurements come from the four-request vLLM traces."
        ),
        "",
        (
            f"The secondary hardware estimate uses {PEAK_BW:.0f} GB/s and {PEAK_TF:.2f} TFLOP/s. "
            "A fused kernel can exceed a measured BF16 library result. All ratios are shown without clipping."
        ),
        "",
        "[Interactive grid](roofline.html) · [All timings and schedules](projections.csv) · [Raw samples and checks](paired.json.gz) · [Calibration](calibration.json) · [Method](../README.md)",
        "",
        "## Coverage",
        "",
        "Counts use unrounded percentages. The 85% column includes cases over 95%. Each projection and token count has equal weight in the geometric means.",
        "",
    ]
    head = [
        "| Group | Cases | Before ≥85% | After ≥85% | After 85–95% | After >95% | Before geomean | After geomean | After min | Geomean speedup |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(head)
    lines.extend(
        counts(f"`{k}`", [r for r in core if r["key"].startswith(k + ".")])
        for k in MODELS
    )
    lines.extend(
        [
            counts("All", core),
            "",
            (
                f"Of the {len(core)} common cases, {sum(r['low_pct'] >= 85 for r in core)} cleared 85% in every run "
                f"and {sum(r['high_pct'] < 85 for r in core)} stayed below it in every run. "
                f"The other {sum(r['low_pct'] < 85 <= r['high_pct'] for r in core)} crossed the threshold between runs. "
                f"Compared with the original selector, {sum(r['speedup'] < 1 / 1.02 for r in core)} took over 2% longer "
                f"on the median and {sum(r['high_speedup'] < 1 / 1.02 for r in core)} took over 2% longer in every run."
            ),
            "",
            *coverage(core),
            "",
            "### Earlier dispatchers",
            "",
            "The before column uses adaptive repack. Each of the other two controls runs in the same randomized rotation. Lesson 03 uses row-major FP8 weights. The previous optional `prepare_tuned` uses its fixed 8 × 512 panel, the grouped output tile and the QKVZ specialization. Each speedup compares the gfx1151 selector with the named control.",
            "",
            "| Model | Lesson 03 | Fixed panel | Adaptive repack | Tuned | vs lesson 03 | vs fixed | vs repack |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for group in (*MODELS, "All"):
        subset = [r for r in core if group == "All" or r["key"].startswith(group + ".")]
        values = " | ".join(
            f"{geometric_mean(r[field] for r in subset):.1f}%"
            for field in ("lesson_pct", "shared_pct", "base_pct", "tuned_pct")
        )
        ratios = " | ".join(
            f"{geometric_mean(r[field] for r in subset):.3f}×"
            for field in ("vs_lesson", "vs_shared", "speedup")
        )
        lines.append(f"| {group} | {values} | {ratios} |")
    lines.extend(
        [
            "",
            "### Weighted by calls in a model pass",
            "",
            "For each row count, multiply each isolated projection time by its actual layer count. Divide the sum of the corresponding ideal times by the sum of the measured times. This estimates the W8A16 part of a pass. The [portions by model](passes.csv) include milliseconds and both rooflines for every M. The [vLLM traces](vllm.md) time actual sequences separately.",
            "",
            "| Model | Calls per pass | Before ≥85% | After ≥85% | Before geomean | After geomean | Lowest after | M at lowest |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    estimates = list(passes(measurements, observations))
    for model in MODELS:
        group = [r for r in estimates if r["model"] == model and r["m"] in MS]
        a, b = ([r[name] for r in group] for name in ("base_pct", "tuned_pct"))
        slowest = min(group, key=lambda r: r["tuned_pct"])
        lines.append(
            f"| {model} | {slowest['calls']} | {sum(v >= 85 for v in a)}/{len(a)} | {sum(v >= 85 for v in b)}/{len(b)} | {geometric_mean(a):.1f}% | {geometric_mean(b):.1f}% | {min(b):.1f}% | {slowest['m']} |"
        )
    if observations:
        lines.extend(
            [
                "",
                "### Batch sizes from five-shot GSM8K",
                "",
                "The [vLLM evaluation](vllm.md) recorded the flattened row count for each forward pass. Every distinct M observed with either backend was measured with all four selectors. Each line uses the observation frequencies from the named backend as a workload for both the original and tuned FP8 kernels. The estimates below weight those isolated timings by the number of steps and calls per step. They exclude input processing, attention, sampling and other kernels. The final columns count distinct projection and M pairs, including separately timed sizes outside the common grid.",
                "",
                "| Workload | Steps | Distinct M | W8A16 calls | Original s | Tuned s | Original % | Tuned % | Speedup | ≥85% | Off-grid pairs |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for key, backends in observations.items():
            for backend, counts_by_m in backends.items():
                frequency = "eval_steps" if backend == "flydsl" else "torch_eval_steps"
                group = [
                    r
                    for r in measurements
                    if r["key"].startswith(key + ".") and r[frequency]
                ]
                assert {r["m"] for r in group} == set(map(int, counts_by_m))

                def weighted(name, group=group, frequency=frequency):
                    return (
                        sum(r["layers"] * r[frequency] * r[name] for r in group) / 1e6
                    )

                before, after, ideal = [
                    weighted(name) for name in ("base_us", "tuned_us", "roof_us")
                ]
                calls = sum(r["layers"] * r[frequency] for r in group)
                hits = sum(r["tuned_pct"] >= 85 for r in group)
                extras = sum(not r["on_grid"] for r in group)
                lines.append(
                    f"| {key} {backend} | {sum(counts_by_m.values())} | {len(counts_by_m)} | {calls:,} | {before:.2f} | {after:.2f} | {100 * ideal / before:.1f}% | {100 * ideal / after:.1f}% | {before / after:.3f}× | {hits}/{len(group)} | {extras} |"
                )
        lines.extend(
            [
                "",
                "The [per-call CSV](projections.csv) and [pass estimates](passes.csv) include the additional lengths. The `eval_steps` and `torch_eval_steps` columns give the FlyDSL and Torch histograms. Select **Observed in GSM8K** in the [interactive view](roofline.html) to inspect those sizes.",
            ]
        )
    lines.extend(["", "### By token count", "", *head])
    for m in ms:
        lines.append(counts(str(m), [r for r in rows if r["m"] == m]))
    lines.extend(
        [
            "",
            "### Additional prefill buckets",
            "",
            "These measurements test the intermediate choices separately. They do not enter the 540-case grid totals. The per-call CSV also includes the actual row counts recorded during the Qwen evaluations.",
            "",
            *head,
        ]
    )
    for m in PREFILLS:
        lines.append(counts(str(m), [r for r in measurements if r["m"] == m]))
    lines.extend(
        [
            "",
            "### By distinct weight shape",
            "",
            "Each row combines all the listed checkpoints for that N × K, over the 20 common token counts. The panel is the single physical layout used across every token count. Percentages are geometric means. The last column identifies the slowest case by its share of the measured roofline.",
            "",
            "| N × K | Projections | Panel | Before | After | Speedup | After ≥85% | Worst case |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for n, k in sorted({(r["n"], r["k"]) for r in core}):
        group = [r for r in core if (r["n"], r["k"]) == (n, k)]
        (panel,) = {r["layout"] for r in measurements if (r["n"], r["k"]) == (n, k)}
        labels = ", ".join(f"`{name}`" for name in sorted({r["key"] for r in group}))
        before, after, gain = (
            geometric_mean(r[field] for r in group)
            for field in ("base_pct", "tuned_pct", "speedup")
        )
        hits = sum(r["tuned_pct"] >= 85 for r in group)
        slow = min(group, key=lambda r: r["tuned_pct"])
        lines.append(
            f"| {n} × {k} | {labels} | {panel} | {before:.1f}% | {after:.1f}% | {gain:.3f}× | {hits}/{len(group)} | {slow['tuned_pct']:.1f}% at M={slow['m']} (`{slow['key']}`) |"
        )
    lines.extend(
        [
            "",
            "### Sensitivity to the ceiling",
            "",
            f"The main comparison uses the fastest measured dense BF16 matrix multiply. The register test keeps the measured read bandwidth and substitutes the [measured WMMA instruction rate](wmma.json) of {wmma_tflops():.2f} TFLOP/s. The hardware estimate uses {PEAK_BW:g} GB/s and {PEAK_TF:g} TFLOP/s. All three use the same timings.",
            "",
            "| Group | Cases | Register test before | Register test after | ≥85% after | Hardware before | Hardware after | ≥85% after |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for group in (*MODELS, "All"):
        subset = [r for r in core if group == "All" or r["key"].startswith(group + ".")]
        row = f"| {group} | {len(subset)} |"
        for ceiling in ("wmma", "peak"):
            a = [r[f"base_{ceiling}_pct"] for r in subset]
            b = [r[f"tuned_{ceiling}_pct"] for r in subset]
            row += f" {geometric_mean(a):.1f}% | {geometric_mean(b):.1f}% | {sum(x >= 85 for x in b)} |"
        lines.append(row)
    lines.extend(
        [
            "",
            "## QAD attention projections",
            "",
            "Times are per call. The last two columns sum the times of the 26 output, 16 QKV and 10 QKVZ projections in one pass. This sum excludes the other layers and attention work.",
            "",
            "| M | Output µs | Output % | QKV µs | QKV % | QKVZ µs | QKVZ % | Before ms | After ms |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m in ms:
        c = [r for r in rows if r["m"] == m and r["key"].startswith("qad.")]
        vals = " | ".join(f"{r['tuned_us']:.1f} | {r['tuned_pct']:.1f}" for r in c)
        lines.append(
            f"| {m} | {vals} | {total(c, 'base_us') / 1000:.3f} | {total(c, 'tuned_us') / 1000:.3f} |"
        )
    lines.extend(
        [
            "",
            "## After tuning, by projection",
            "",
            "Values below 85% are bold. Each table shows a percentage of the same empirical roofline. Empty cells indicate sizes outside the benchmark.",
            "",
        ]
    )
    for start in range(0, len(ms), 7):
        part = ms[start : start + 7]
        lines.extend(
            [
                "| Projection | N × K | " + " | ".join(map(str, part)) + " |",
                "| --- | --- |" + " ---: |" * len(part),
            ]
        )
        for key, spec in CASES.items():
            vals = {r["m"]: r["tuned_pct"] for r in rows if r["key"] == key}
            entries = " | ".join(
                (f"**{vals[m]:.1f}**" if vals[m] < 85 else f"{vals[m]:.1f}")
                if m in vals
                else "—"
                for m in part
            )
            lines.append(f"| `{key}` | {spec['n']} × {spec['k']} | {entries} |")
        lines.append("")
    lines.extend(
        [
            *repeatability(docs),
            *accuracy(docs),
            "## Misses and regressions",
            "",
            "Every point below the 85% floor or more than 2% slower than the starting selector is listed here. The range spans independent run medians.",
            "",
            "| Projection | M | Before µs | After µs | After % | Range % | Speedup |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in sorted(measurements, key=lambda r: r["tuned_pct"]):
        if r["tuned_pct"] < 85 or r["speedup"] < 1 / 1.02:
            lines.append(
                f"| `{r['key']}` | {r['m']} | {r['base_us']:.2f} | {r['tuned_us']:.2f} | {r['tuned_pct']:.2f} | {r['low_pct']:.2f}–{r['high_pct']:.2f} | {r['speedup']:.3f}× |"
            )
    return "\n".join(lines) + "\n"


def explorer(path, rows):
    """Embed just the fields used by the offline view."""
    fields = [
        "key",
        "projection",
        "layers",
        "on_grid",
        "eval_steps",
        "torch_eval_steps",
        "m",
        "n",
        "k",
        "roof_us",
        "peak_us",
        "wmma_us",
        "base_us",
        "tuned_us",
        "speedup",
        "tuned_gbps",
        "tuned_tflops",
        "low_pct",
        "high_pct",
        "layout",
        "tile",
    ]
    data = {
        "data": [{k: r[k] for k in fields} for r in rows],
        "prefills": PREFILLS,
        "models": {key: info["model"] for key, info in MODELS.items()},
        "refs": {
            "measured": {
                "bw": BW,
                "tf": TF,
                "label": "Measured dense BF16",
                "time": "roof_us",
            },
            "wmma": {
                "bw": BW,
                "tf": wmma_tflops(),
                "label": "Register WMMA",
                "time": "wmma_us",
            },
            "peak": {
                "bw": PEAK_BW,
                "tf": PEAK_TF,
                "label": "Hardware peak",
                "time": "peak_us",
            },
        },
    }
    template = (HERE / "explorer.html").read_text()
    values = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    path.write_text(template.replace("__PERF_DATA__", values))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "runs",
        type=Path,
        nargs="*",
        help="Run directories to archive. Omit to read the saved samples.",
    )
    args = p.parse_args()
    if args.runs:
        write_archive(ARCHIVE, args.runs)
    docs = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    assert all(not d["meta"]["quick"] for d in docs)
    rows = list(summarize(docs))
    explorer(RESULTS / "roofline.html", rows)
    csv_report(RESULTS / "projections.csv", rows)
    csv_report(
        RESULTS / "passes.csv", list(passes(rows, docs[0]["meta"]["observations"]))
    )
    (RESULTS / "paired.md").write_text(make_report(rows, docs))
