"""Rebuild the end-to-end scorecard from recorded timings. No GPU work."""

import argparse
import csv
import json
import math
from collections import Counter
from html import escape
from pathlib import Path
from statistics import median

import torch
from common import ACT, HERE, MOE, RESULTS, SHAPES, digest, lesson
from graph_nodes import checked
from issued import utilization
from tune import rows


def calibration(paths):
    data = [json.loads(p.read_text()) for p in paths]
    assert all(d["device"] == data[0]["device"] for d in data)

    def fastest(kind, key="tflops", mode=None):
        return max(
            item[key]
            for study in data
            for item in study[kind]
            if mode is None or item["mode"] == mode
        )

    return {
        "gbps": fastest("read", "gbps"),
        "dense": fastest("dense"),
        "dot": fastest("dot"),
        "fused": fastest("wmma", mode="both"),
        "register": fastest("wmma", mode="wmma"),
    }


def percentile(values, q):
    ordered = sorted(values)
    pos = q * (len(values) - 1)
    i, j = math.floor(pos), math.ceil(pos)
    return ordered[i] + (ordered[j] - ordered[i]) * (pos - i)


def compact(values):
    return json.dumps(values, separators=(",", ":"))


def summarize(record, selector, rates, *, snapshot=False):
    model, m = record["model"], record["m"]
    h, i, e, top = SHAPES[model]
    shape = m, h, e, i, top
    counts = record["counts"]
    active = sum(c > 0 for c in counts)
    routes = m * top
    assert sum(counts) == routes and len(counts) == e and active
    assert record["label"] == selector.select_config(*shape)
    preset = selector._preset(shape)
    assert compact(record["selector"]) == compact(preset)
    assert record["pinned_equal"]
    if not snapshot:
        assert record["pass"]
    branch = record["versus"].get("specialist_selector")
    decision = (
        "reused" if record["same"] else "selector" if record["pass"] else "specialist"
    )
    (op, g), (other, d), end = preset
    spec = selector._workspace_spec(shape)
    scratch = sum(
        math.prod(dims) * torch.empty((), dtype=dtype).element_size()
        for _, dims, dtype in spec
    )
    us = record["us"]["selector"]
    p50 = median(us)
    paired = record["versus"]["tuned_selector"]
    size = active * (3 * h * i * 9 // 16 + 8) + 4 * m * h + 8 * routes
    flops = 6 * routes * h * i
    stream = size / (rates["gbps"] * 1e3)

    def ideal(kind):
        def rate(op):
            return (
                rates["dot"]
                if op in {"dot", "quant_dot", "dot_sum", "quant_sum"}
                else rates[kind]
            )

        return flops / (3 * 1e6) * (2 / rate(op) + 1 / rate(other))

    compute = ideal("dense")
    best = max(stream, compute)
    dense = 100 * best / p50
    fused = 100 * max(stream, ideal("fused")) / p50
    return {
        "model": model,
        "m": m,
        "hidden": h,
        "intermediate": i,
        "experts": e,
        "top_k": top,
        "activation": ACT.get(model, "silu"),
        "seed": record["seed"],
        "active": active,
        "routes_per_active": routes / active,
        "max_routes": max(counts),
        "banks": record["copies"],
        "label": record["label"],
        "family": record["family"],
        "gate": op,
        "down": other,
        "gate_layout": compact(g),
        "down_layout": compact(d),
        "finish": compact(end),
        "scratch_bytes": scratch,
        "rounds": len(us),
        "p10_us": percentile(us, 0.10),
        "p50_us": p50,
        "p90_us": percentile(us, 0.90),
        "default_us": median(record["us"]["default"]),
        "specialist": record["lesson"],
        "specialist_us": median(record["us"]["specialist"]),
        "vs_specialist_pct": branch["saved_pct"] if branch else "",
        "vs_specialist_wins": branch["wins"] if branch else "",
        "decision": decision,
        "control": record["control"],
        "tuned_us": paired["old_us"],
        "paired_wins": paired["wins"],
        "saved_pct": paired["saved_pct"],
        "min_bytes": size,
        "useful_flops": flops,
        **utilization(preset, counts, h, i, top),
        "useful_gbps": size / p50 / 1e3,
        "useful_tflops": flops / p50 / 1e6,
        "stream_us": stream,
        "compute_us": compute,
        "ideal_us": best,
        "limit": "memory" if stream >= compute else "compute",
        "roof_pct": dense,
        "status": "above 95"
        if dense > 95
        else "85 to 95"
        if dense >= 85
        else "below 85",
        "rounds_at_85": sum(t <= best / 0.85 for t in us),
        "rounds_at_95": sum(t <= best / 0.95 for t in us),
        "target85_us": best / 0.85,
        "target95_us": best / 0.95,
        "to85_us": max(0, p50 - best / 0.85),
        "to95_us": max(0, p50 - best / 0.95),
        "scaled_compute_us": ideal("fused"),
        "scaled_roof_pct": fused,
    }


def values(path, lessons, calibrations, graphs=None, *, snapshot=False):
    data = rows(path)
    header = next(data)
    mod = lesson(lessons, 8)
    assert header["modules"]["8"] == digest(mod.__file__)
    for p in calibrations:
        assert json.loads(p.read_text())["device"] == header["device"]
    rates = calibration(calibrations)
    records = [summarize(row, mod, rates, snapshot=snapshot) for row in data]
    assert len(records) == 70 and len({r["label"] for r in records}) == 70
    if graphs is not None:
        submissions = checked(graphs, mod, header["device"])
        for record in records:
            trace = submissions[record["label"]]
            assert trace["seed"] == record["seed"]
            record["kernel_launches"] = trace["nodes"]["kernel"]
            record["memsets"] = trace["nodes"].get("memset", 0)
            record["launch_order"] = " ".join(trace["order"])
    records.sort(key=lambda r: (list(SHAPES).index(r["model"]), r["m"]))
    return records, rates


def write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        for r in records:
            writer.writerow(
                {key: f"{v:.6f}" if isinstance(v, float) else v for key, v in r.items()}
            )


def named_preset(preset):
    """Show the actual selector fields, including any per-family defaults."""
    gate, down, finish = preset

    def projection(pair):
        method, layout = pair
        if hasattr(layout, "_asdict"):
            fields = layout._asdict()
        else:
            # Earlier pilot kernels used position-only tuples.
            native = ("vec", "lanes", "buffer", "repeat", "strip", "compact")
            names = {
                "quant_dot": native,
                "quant_sum": native,
                "panel": ("bm", "bn", "bk", "gm", "gn", "xor", "masked", "tie"),
                "dot": ("rows", "groups", "lanes", "strip"),
                "dot_sum": ("groups", "lanes"),
                "wave": ("rows", "groups", "load", "split"),
                "cooperative": ("bm", "bn", "bk", "gm", "gn", "flags"),
            }[method]
            fields = dict(zip(names, layout, strict=True))
        return {"method": method, **fields}

    def options(data, names):
        if data is None:
            return None
        return dict(zip(names[: len(data)], data, strict=True))

    token, route, reduction, *schedule = finish
    worklist = schedule[0] if schedule else None
    return {
        "gate_up": projection(gate),
        "down": projection(down),
        "token_encoding": options(
            token, ("threads", "shuffle", "wide", "rows", "store_width", "packed_peak")
        ),
        "route_encoding": options(
            route,
            ("threads", "shuffle", "wide", "read_hint", "write_hint")
            if route and len(route) == 5
            else ("threads", "shuffle", "wide", "rows", "store_width", "packed_peak"),
        ),
        "reduction": options(reduction, ("vector", "threads", "buffer", "mode")),
        "worklist": options(
            worklist, ("threads", "retain", "merged", "route_limit", "strategy")
        ),
    }


def presets(path, selector, records):
    configs = {}
    for record in records:
        key = record["label"]
        h, i, e, k = SHAPES[record["model"]]
        shape = record["m"], h, e, i, k
        layout = selector._preset(shape, key)
        assert selector._preset(shape) == layout
        info = named_preset(layout)
        if "kernel_launches" in record:
            info["dispatch"] = {
                "kernel_launches": record["kernel_launches"],
                "memsets": record["memsets"],
                "order": record["launch_order"].split(),
            }
        for name, code in (("gate_up", "gate_layout"), ("down", "down_layout")):
            assert compact(list(info[name].values())[1:]) == record[code]
        configs[key] = {
            "shape": dict(
                zip(
                    ("tokens", "hidden", "experts", "intermediate", "top_k"),
                    shape,
                    strict=True,
                )
            ),
            "activation": record["activation"],
            **info,
            "scratch_bytes": record["scratch_bytes"],
        }
    assert len(configs) == 70 and set(configs) == set(selector._PRESETS)
    path.write_text(json.dumps(configs, indent=2, allow_nan=False) + "\n")


def table(path, records):
    lines = [
        "# RDNA 4 · Full-layer timings",
        "",
        "Each row includes routing preparation, both FP8 conversions, both projections, activation, weighting and reduction. Times use HIP graph medians in microseconds. Savings use the paired median against the fastest screened lesson 04 configuration. The 85% column gives the maximum latency for the primary target.",
        "",
        "The primary roof uses streaming bandwidth and dense FP8 or dot4 throughput. The K16 column replaces only the WMMA compute rate with the measured register loop including weight expansion and block scaling. [Calibration and protocol](README.md) · [All fields and layouts](grid.csv) · [Named presets](presets.json)",
        "",
    ]
    if "kernel_launches" in records[0]:
        lines += [
            "The Kernels column counts GPU kernel nodes in a [captured HIP graph](results/graph_nodes.jsonl) for one layer call. The preset lists the submission order. A separate memory clear, if present, appears under `memsets` in the CSV.",
            "",
        ]
    lines += [
        "The **Keep** column compares the selector with the earlier specialist on the same inputs. A lesson number keeps the specialist for that case. An equals sign marks reuse. The table shows the measured selector latency even when the specialist won. See [the paired results](results/qualified.jsonl) for all rounds.",
        "",
        "## Coverage by token count",
        "",
        "The first three counts split the cases by median latency. The last column counts cases where even the 90th percentile latency meets the 85% budget. [The CSV](grid.csv) gives the number of rounds meeting each threshold and the remaining time to save at both cutoffs.",
        "",
        "| Tokens | Below 85% | 85–95% | Above 95% | ≥85% at p90 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for lo, hi in (
        (1, 16),
        (32, 128),
        (256, 512),
        (1024, 2048),
        (4096, 8192),
        (1, 8192),
    ):
        group = [r for r in records if lo <= r["m"] <= hi]
        bins = Counter(r["status"] for r in group)
        stable = sum(r["p90_us"] <= r["target85_us"] for r in group)
        label = "All 70" if len(group) == 70 else f"{lo:,}–{hi:,}"
        lines.append(
            f"| {label} | {bins['below 85']} | {bins['85 to 95']} | {bins['above 95']} | {stable}/{len(group)} |"
        )
    lines.append("")
    for model in SHAPES:
        h, i, e, top = SHAPES[model]
        group = [r for r in records if r["model"] == model]
        count = sum(r["roof_pct"] >= 85 for r in group)
        lines += [
            f"## {model}",
            "",
            f"H = {h}, I = {i}, E = {e}, top-{top}. {count} of 14 cases reached at least 85%.",
            "",
            "| M | Active | Gate / down | Kernels | Tuned 04 µs | Selector µs | Keep | Saved | 85% µs | Roof | K16 |",
            "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in group:
            keep = {
                "selector": "PR",
                "specialist": f"0{r['specialist']}",
                "reused": "=",
            }[r["decision"]]
            lines.append(
                f"| {r['m']} | {r['active']} | {r['gate']} / {r['down']} | {r.get('kernel_launches', '—')} | {r['tuned_us']:,.2f} | {r['p50_us']:,.2f} | {keep} | {r['saved_pct']:.1f}% | {r['target85_us']:,.2f} | {r['roof_pct']:.2f}% | {r['scaled_roof_pct']:.2f}% |"
            )
        lines.append("")
    path.write_text("\n".join(lines))


def color(pct):
    if pct > 95:
        return "#166451", "#ffffff"
    if pct >= 85:
        return "#9de2c7", "#093c33"
    if pct >= 70:
        return "#d9e7f9", "#18385e"
    if pct >= 50:
        return "#ffe5ab", "#674510"
    return "#f9c4ae", "#73290d"


def heatmap(path, records, rates):
    cells = {(r["model"], r["m"]): r for r in records}
    passed = sum(r["roof_pct"] >= 85 for r in records)
    chunks = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 626" role="img" aria-labelledby="title desc">',
        '<title id="title">RDNA 4 NVFP4 W8A8 full-layer performance by shape and token count</title>',
        f'<desc id="desc">{passed} of 70 cases reach at least 85 percent of the primary roof. Each cell shows percent and median latency in microseconds. The adjacent Markdown table gives exact values.</desc>',
        '<rect width="1440" height="626" rx="12" fill="#f7fafc"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#18283a">',
    ]

    def label(x, y, text, size=16, weight=400, anchor="start", color="#18283a"):
        chunks.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(text))}</text>'
        )

    label(32, 44, "RDNA 4   /   NVFP4 W8A8 MoE", 27, 700)
    label(
        32,
        77,
        "Full layer from BF16 input to reduced BF16 output     ·     Radeon AI PRO R9700",
        18,
    )
    label(1406, 45, f"{passed} / 70", 32, 700, "end", "#166451")
    label(1406, 77, "at least 85% of the roof", 17, 500, "end")
    left = 152
    label(32, 127, "Tokens", 16, 700)
    for power in range(14):
        label(left + power * 90 + 43, 127, f"{1 << power:,}", 16, 700, "middle")
    for index, model in enumerate(SHAPES):
        y = 141 + index * 72
        label(32, y + 29, model, 18, 700)
        label(32, y + 50, f"top-{SHAPES[model][3]}", 14, 400, color="#52667a")
        for power in range(14):
            x = left + power * 90
            r = cells[model, 1 << power]
            rate = r["roof_pct"]
            bg, fg = color(rate)
            tooltip = f"{r['label']}   {r['gate']} / {r['down']}   {r['p50_us']:.2f} µs   {rate:.2f}%   {r['limit']} limit"
            chunks.append(
                f'<g><title>{escape(tooltip)}</title><rect x="{x}" y="{y}" width="86" height="67" rx="7" fill="{bg}"/>'
            )
            label(x + 43, y + 29, f"{rate:.1f}%", 18, 700, "middle", fg)
            latency = r["p50_us"]
            label(
                x + 43,
                y + 50,
                f"{latency:.1f}" if latency < 1000 else f"{latency:,.0f}",
                15,
                400,
                "middle",
                fg,
            )
            chunks.append("</g>")
    label(32, 540, "Roof reached", 16, 700)
    for j, (pct, bucket) in enumerate(
        ((40, "<50%"), (55, "50–<70%"), (75, "70–<85%"), (90, "85–95%"), (98, ">95%"))
    ):
        x = 176 + j * 162
        chunks.append(
            f'<rect x="{x}" y="524" width="22" height="18" rx="3" fill="{color(pct)[0]}"/>'
        )
        label(x + 31, 540, bucket, 16)
    label(1406, 540, "Lower line gives median µs", 16, 500, "end")
    label(
        32,
        590,
        f"Measured limits     {rates['gbps']:.1f} GB/s reads     ·     {rates['dense']:.1f} TFLOP/s dense FP8     ·     {rates['dot']:.1f} TFLOP/s dot4",
        16,
        500,
        color="#465b72",
    )
    chunks.append("</g></svg>")
    path.write_text("\n".join(chunks) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=RESULTS / "qualified.jsonl")
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--graphs", type=Path)
    parser.add_argument(
        "--snapshot",
        action="store_true",
        help="Report the draft PR including losses. Audit the specialist progression separately.",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        nargs="+",
        default=[RESULTS / "calibration-first.json", RESULTS / "calibration.json"],
    )
    args = parser.parse_args()
    graphs = args.graphs
    if graphs is None and args.data == RESULTS / "qualified.jsonl":
        graphs = RESULTS / "graph_nodes.jsonl"
    if args.snapshot:
        from audit import process, write

        paths = {p.stem: p for p in RESULTS.glob("*.jsonl")}
        paths["qualified"] = args.data
        progression = process(paths, args.lessons, False, snapshot=True)
    records, rates = values(
        args.data, args.lessons, args.calibration, graphs, snapshot=args.snapshot
    )
    args.out.mkdir(parents=True, exist_ok=True)
    if args.snapshot:
        write(args.out / "progression.csv", progression)
        print("Selector vs specialist", Counter(r["decision"] for r in records))
    write_csv(args.out / "grid.csv", records)
    presets(args.out / "presets.json", lesson(args.lessons, 8), records)
    table(args.out / "timings.md", records)
    heatmap(args.out / "grid.svg", records, rates)
    print("Rates", rates)
    print("Grid", Counter(r["status"] for r in records))
    for name in SHAPES:
        group = [r for r in records if r["model"] == name]
        print(name, " ".join(f"{r['roof_pct']:.1f}" for r in group))


if __name__ == "__main__":
    main()
