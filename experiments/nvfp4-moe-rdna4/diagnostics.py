"""Join the independent stage, counter and cache measurements with the qualified grid."""

import argparse
import json
import math
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median

from common import HERE, MOE, RESULTS, digest, lesson, paired
from counters import summarize
from report import values, write_csv
from tune import rows


def checked(path, selector, device):
    items = rows(path)
    header = next(items)
    owner = header.get(
        "selector",
        header.get("modules", {}).get("8", header.get("source")),
    )
    assert owner == selector and header["device"] == device
    yield from items


def indexed(records):
    table = {}
    for r in records:
        k = r["model"], r["m"]
        assert k not in table
        table[k] = r
    return table


def timing(item, name):
    return median(item["us"][name]) if name in item["us"] else None


def projection_budget(row, gate_us, down_us):
    """Throughput needed even if every microsecond goes to the projections."""
    gate = row["gate_fill_pct"] / 100
    down = row["down_fill_pct"] / 100
    assert 0 < gate <= 1 and 0 < down <= 1
    unit = row["useful_flops"] / 3e6
    work = row["issued_flops"] / 1e6
    assert math.isclose(work, 2 * unit / gate + unit / down)
    budget = row["target85_us"]
    return {
        "gate_useful_tflops": 2 * unit / gate_us,
        "down_useful_tflops": unit / down_us,
        "gate_issued_tflops": 2 * unit / (gate_us * gate),
        "down_issued_tflops": unit / (down_us * down),
        "projections_us": gate_us + down_us,
        "projections_over_target": gate_us + down_us > budget,
        "target_budget_us": budget - gate_us - down_us,
        "target85_useful_tflops": 3 * unit / budget,
        "target85_issued_tflops": work / budget,
        "wmma_only": all(
            row[operation] in {"panel", "striped", "wave", "cooperative"}
            for operation in ("gate", "down")
        ),
    }


def diagnostics(grid, stages, counters, traffic, scales):
    result = []
    for row in grid:
        k = row["model"], row["m"]
        stage = stages.pop(k)
        profile = counters.pop(k)
        cache = traffic.pop(k, None)
        assert profile["label"] == row["label"]
        assert profile["ideal_bytes"] == row["min_bytes"]
        assert (cache is not None) == (row["m"] <= 128)
        for check in (stage, profile):
            assert check["seed"] == row["seed"] and check["active"] == row["active"]
            assert check["copies"] == row["banks"]
        for key, value in summarize(profile).items():
            assert profile[key] == value
        for kind in ("check", "stage_check"):
            check = stage[kind]
            assert 0 <= check["relative_l2"] < 0.002 and math.isfinite(check["max_abs"])
        assert set(stage["us"]) == {"full", *stage["calls"]}
        extras = stage["extra_buffers"]
        for name, count in extras.items():
            assert count in (0, 1, 2)
            if count:
                assert stage["calls"][name] >= 4 and stage["calls"][name] % 2 == 0
        us = {name: median(v) for name, v in stage["us"].items() if name != "full"}
        slowest = max(us, key=us.get)
        entry = {
            "model": row["model"],
            "m": row["m"],
            "p50_us": row["p50_us"],
            "roof_pct": row["roof_pct"],
            "target85_us": row["target85_us"],
            "longest_stage": slowest,
            "longest_stage_us": us[slowest],
            "stage_over_target": us[slowest] > row["target85_us"],
            "dispatches": len(profile["samples"][0]),
            "gate_extra_buffers": extras["gate_route"],
            "down_extra_buffers": extras["down_reduce"],
            "gate_fill_pct": row["gate_fill_pct"],
            "down_fill_pct": row["down_fill_pct"],
            "math_fill_pct": row["math_fill_pct"],
            **{
                name + "_us": timing(stage, name)
                for name in (
                    "schedule",
                    "schedule_token",
                    "token",
                    "gate",
                    "gate_route",
                    "route",
                    "down",
                    "down_reduce",
                    "reduce",
                    "full",
                )
            },
            "ideal_bytes": profile["ideal_bytes"],
            "gl2_read_bytes": profile["read_bytes"],
            "min_read_bytes": profile["ideal_read_bytes"],
            "gl2_read_over_ideal": profile["read_ratio"],
        }
        # Report useful operations over the isolated stage's latency. Include
        # any conversions or reductions that share scratch with that stage.
        gate = us.get("gate", us.get("gate_route"))
        down = us.get("down", us.get("down_reduce"))
        entry.update(projection_budget(row, gate, down))
        for name in ("primary", "larger"):
            entry[name + "_active_mib"] = cache["active_mib"][name] if cache else None
            entry[name + "_us"] = timing(cache, name) if cache else None
        if cache:
            assert cache["seed"] == row["seed"] and cache["active"] == row["active"]
            assert cache["copies"]["primary"] == row["banks"]
            assert (
                abs(
                    cache["change_pct"]
                    - 100 * (entry["larger_us"] / entry["primary_us"] - 1)
                )
                < 1e-8
            )
        entry["larger_change_pct"] = cache["change_pct"] if cache else None
        addresses = scales.pop(k, None)
        assert bool(addresses) == bool(cache)
        if addresses:
            assert addresses["seed"] == row["seed"]
            assert addresses["active"] == row["active"]
            assert addresses["copies"] == row["banks"]
            assert addresses["packed_mib"] == 8 * addresses["scale_mib"]["primary"]
            assert addresses["reuse"] == paired(
                addresses["us"]["spread"], addresses["us"]["primary"]
            )
            assert math.isclose(
                addresses["change_pct"],
                100 * (timing(addresses, "spread") / timing(addresses, "primary") - 1),
                abs_tol=1e-8,
            )
        for name in ("primary", "spread"):
            entry["scales_" + name + "_mib"] = (
                addresses["scale_mib"][name] if addresses else None
            )
            entry["scales_" + name + "_us"] = (
                timing(addresses, name) if addresses else None
            )
        entry["scales_change_pct"] = addresses["change_pct"] if addresses else None
        # Keep the same useful work, calibrated rates and expert count in
        # each sensitivity test. Only the working set changes.
        for name in ("primary", "larger", "scales_primary", "scales_spread"):
            latency = entry[name + "_us"]
            entry[name + "_roof_pct"] = (
                100 * row["ideal_us"] / latency if latency is not None else None
            )
        result.append(entry)
    assert not stages and not counters and not traffic and not scales
    return result


def holdouts(data):
    output = []
    for r in data:
        times = r["us"]
        s = paired(times["tuned"], times["auto"])
        assert s == r["paired"] and r["pinned_equal"]
        best = min(
            (name for name in times if name != "tuned"), key=lambda k: median(times[k])
        )
        assert r["best"] == best
        output.append(
            {
                **{
                    k: r[k]
                    for k in (
                        "suite",
                        "case",
                        "m",
                        "active",
                        "peak",
                        "label",
                        "control",
                    )
                },
                "tuned_us": s["old_us"],
                "selector_us": s["new_us"],
                "wins": s["wins"],
                "rounds": s["rounds"],
                "saved_pct": s["saved_pct"],
                "pass": s["pass"],
                "fastest": best,
                "fastest_us": median(times[best]),
                "gap_pct": r["gap_pct"],
                "relative_l2": r["checks"]["auto"]["relative_l2"],
            }
        )
    assert len(output) == 125
    return output


def limits(path):
    data = rows(path)
    header = next(data)
    by_mode = defaultdict(list)
    for r in data:
        m, n, _, _, decode, scale = r["config"]
        rate = header["steps"] * header["waves"] * m * n * 32 / median(r["us"]) / 1e6
        assert rate == r["tflops"] and len(r["us"]) == header["rounds"]
        by_mode[decode, scale].append((rate, r["config"]))
    assert len(by_mode) == 4
    return {mode: max(v) for mode, v in sorted(by_mode.items())}


def stage_chart(path, records):
    """Compare the measured layer and isolated stages to the same 85% budget."""
    groups = [r for r in records if r["m"] in (512, 2048, 8192)]
    assert len(groups) == 15
    colors = ("#648696", "#1f5778", "#51b1a0", "#df9d46", "#8d668c")
    names = ("Setup and input", "Gate/up", "Route encoding", "Down", "Reduction")

    def parts(r):
        def component(*names):
            return sum(r.get(k + "_us") or 0 for k in names)

        return (
            component("token", "schedule_token", "schedule"),
            component("gate", "gate_route"),
            component("route"),
            component("down", "down_reduce"),
            component("reduce"),
        )

    maximum = max(max(sum(parts(r)), r["p50_us"]) / r["target85_us"] for r in groups)
    ticks = max(4, math.ceil(2 * maximum))
    width = 770 / (0.5 * ticks)
    origin = 270
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1350" height="865" viewBox="0 0 1350 865" role="img" aria-labelledby="t d">',
        '<title id="t">RDNA 4 prefill timing by stage</title>',
        '<desc id="d">For each geometry a diamond marks complete latency. Stacked bars show independent measurements relative to the maximum latency for 85 percent of the dense or memory reference.</desc>',
        '<rect width="1350" height="865" fill="#fafbf9" rx="12"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#142e41">',
    ]

    def label(x, y, body, size=16, weight=400, anchor="start", color="#142e41"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(body)}</text>'
        )

    def diamond(x, y):
        out.append(
            f'<path d="M{x:.2f},{y - 9} l8,9 -8,9 -8,-9 Z" fill="#162238" stroke="white" stroke-width="2"/>'
        )

    label(30, 44, "Where prefill spends its time", 29, 700)
    label(
        30,
        78,
        "Each row has its own latency budget for reaching 85% of the primary roof. A shorter bar is better.",
        18,
    )
    for x, color, name in zip((30, 250, 400, 610, 744), colors, names, strict=True):
        out.append(
            f'<rect x="{x}" y="103" width="20" height="16" rx="3" fill="{color}"/>'
        )
        label(x + 30, 117, name)
    diamond(930, 111)
    label(948, 117, "Timed full layer")
    label(30, 166, "Model", 16, 700)
    label(235, 166, "M", 16, 700, "end")
    label(1165, 166, "Budget µs", 16, 700, "end")
    label(1318, 166, "Layer µs", 16, 700, "end")
    for tick in range(ticks + 1):
        x = origin + width * tick * 0.5
        if tick != 2:
            out.append(
                f'<path d="M{x:.2f} 180 V786" stroke="#d3e0e4" stroke-width="1"/>'
            )
        label(
            x,
            166,
            "Budget" if tick == 2 else f"{tick * 0.5:.1f}×",
            16,
            700 if tick == 2 else 400,
            "middle",
        )

    for j, r in enumerate(groups):
        y = 202 + 37 * j + 12 * (j // 3)
        if j % 3 == 0:
            label(30, y + 42, r["model"], 18, 700)
            if j:
                out.append(f'<path d="M30 {y - 24} H1318" stroke="#d3e0e4"/>')
        label(235, y + 6, f"{r['m']:,}", 17, 400, "end")
        x = origin
        budget = r["target85_us"]
        for t, color, name in zip(parts(r), colors, names, strict=True):
            if t:
                dx = width * t / budget
                out.append(
                    f'<rect x="{x:.2f}" y="{y - 10}" width="{dx:.2f}" height="20" fill="{color}"><title>{name} {t:.2f} µs</title></rect>'
                )
                x += dx
        label(1165, y + 6, f"{budget:,.1f}", 17, 400, "end")
        label(1318, y + 6, f"{r['p50_us']:,.1f}", 17, 700, "end")
    x = origin + width
    out.append(
        f'<path d="M{x:.2f} 180 V786" stroke="#142e41" stroke-dasharray="5 4" stroke-width="2"/>'
    )
    for j, r in enumerate(groups):
        diamond(
            origin + width * r["p50_us"] / r["target85_us"],
            202 + 37 * j + 12 * (j // 3),
        )
    label(
        30,
        817,
        "Stages are timed separately, so their sum can differ from the full layer. Only the diamond determines the score.",
        16,
    )
    label(
        30,
        843,
        "A combined measurement includes route encoding with gate/up or reduction with down when they reuse a scratch window.",
        16,
    )
    out.append("</g></svg>")
    path.write_text("\n".join(out) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    selector = digest(lesson(MOE, 8).__file__)
    cfgs = [RESULTS / "calibration.json", RESULTS / "calibration-first.json"]
    device = json.loads(cfgs[0].read_text())["device"]
    grid, _ = values(RESULTS / "qualified.jsonl", MOE, cfgs)

    def read(stem):
        return checked(RESULTS / (stem + ".jsonl"), selector, device)

    data = diagnostics(
        grid,
        *(
            indexed(read(k))
            for k in ("breakdown", "counters", "traffic", "scale-traffic")
        ),
    )
    checks = holdouts(read("holdouts"))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "diagnostics.csv", data)
    write_csv(args.out / "routes.csv", checks)
    stage_chart(args.out / "stages.svg", data)
    print(
        "One isolated stage exceeds 85% time budget",
        sum(r["stage_over_target"] for r in data),
    )
    for key in ("larger_change_pct", "scales_change_pct", "gl2_read_over_ideal"):
        scores = [r[key] for r in data if r[key] is not None]
        print(key, min(scores), median(scores), max(scores))
    for key in ("primary", "larger", "scales_primary", "scales_spread"):
        fractions = [r[key + "_roof_pct"] for r in data if r["m"] <= 128]
        print(
            key,
            "at or above 85%",
            sum(f >= 85 for f in fractions),
            "of",
            len(fractions),
        )
    print("Recorded routes", len(checks), "wins", sum(r["pass"] for r in checks))
    print(
        "Median and worst gap",
        median(r["gap_pct"] for r in checks),
        max(r["gap_pct"] for r in checks),
    )
    registers = limits(RESULTS / "limits.jsonl")
    wmma = [r for r in data if r["wmma_only"]]
    rate, _ = registers[False, True]
    for label in ("useful", "issued"):
        print(
            "WMMA roofs requiring more than the scale-only register control",
            label,
            sum(r[f"target85_{label}_tflops"] > rate for r in wmma),
            "of",
            len(wmma),
        )
    for key, (rate, layout) in registers.items():
        print("Register loop", key, round(rate, 3), layout)


if __name__ == "__main__":
    main()
