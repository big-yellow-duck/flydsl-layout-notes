"""Compare RDNA 3 handoff submissions and RDNA 4 graphs on matched routes."""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from unittest.mock import patch

from common import HERE, MOE, RESULTS, SHAPES, digest, lesson, load
from report import values, write_csv
from tune import rows

PREVIOUS = HERE.parent / "nvfp4-moe-selector"


def by_case(records):
    items = list(records)
    table = {(r["model"], r["m"]): r for r in items}
    assert len(items) == 70 and set(table) == {
        (model, 1 << j) for model in SHAPES for j in range(14)
    }
    return table


def compare(grid, draws):
    """Use each device's own roof. Keep normalized times and wall times separate."""
    old = load(PREVIOUS / "report.py")
    # The handoff's counter reader imports its own report by module name.
    with patch.dict(sys.modules, {"report": old}):
        sequence = load(PREVIOUS / "counters.py").sequence
    samples = rows(PREVIOUS / "samples.jsonl")
    rates = old.calibration(next(samples))
    original = by_case(samples)
    tuned = by_case(rows(PREVIOUS / "handoff/roof-retune.jsonl"))
    measured = by_case(draws)
    result = []
    for key, row in by_case(grid).items():
        model, m = key
        prev, base, cur = tuned[key], original[key], measured[key]
        assert prev["seed"] == base["seed"] == cur["seed"] == row["seed"]
        assert prev["counts"] == base["counts"] == cur["counts"]
        h, i, e, top = SHAPES[model]
        assert prev["shape"] == [h, i, e, top]
        layout = prev["cur_layout"]
        schedule = layout["schedule"]
        order = sequence(schedule, m, e, top, layout["gate_rows"])
        # The original handoff scales the baseline by the observed median
        # ratio. Using cur_us directly would change its reported score.
        normalized = prev["baseline_us"] * prev["cur_us"] / prev["old_us"]
        assert math.isclose(normalized, prev["updated_us"], abs_tol=1e-5)
        stats = old.analyze(
            dict(prev, schedule=schedule, layout=layout, us=[normalized]), *rates
        )
        assert math.isclose(stats["roof_pct"], prev["updated_roof_pct"], abs_tol=1e-5)
        assert stats["ideal_bytes"] == row["min_bytes"]
        assert row["kernel_launches"] + row["memsets"] == len(
            row["launch_order"].split()
        )
        result.append(
            {
                "model": model,
                "m": m,
                "active_experts": row["active"],
                "min_bytes": row["min_bytes"],
                "rdna3_schedule": schedule,
                "rdna3_submissions": len(order),
                "rdna3_order": " ".join(stage for stage, _ in order),
                "rdna4_gate": row["gate"],
                "rdna4_down": row["down"],
                "rdna4_kernels": row["kernel_launches"],
                "rdna4_memsets": row["memsets"],
                "rdna4_order": row["launch_order"],
                "rdna3_copies": prev["copies"],
                "rdna4_copies": cur["copies"],
                "rdna3_wall_us": prev["cur_us"],
                "rdna3_normalized_us": normalized,
                "rdna4_wall_us": row["p50_us"],
                "rdna3_limit": prev["updated_limit"],
                "rdna4_limit": row["limit"],
                "rdna3_roof_pct": stats["roof_pct"],
                "rdna4_roof_pct": row["roof_pct"],
            }
        )
    return result


def summary(records):
    projections = {v for r in records for v in (r["rdna4_gate"], r["rdna4_down"])}
    pairs = Counter((r["rdna4_gate"], r["rdna4_down"]) for r in records)
    print(len(projections), "projection methods,", len(pairs), "gate/down pairs")
    for pair, count in pairs.most_common():
        print(" / ".join(pair), count)
    for lo, hi in (
        (1, 16),
        (32, 128),
        (256, 512),
        (1024, 2048),
        (4096, 8192),
        (1, 8192),
    ):
        cases = [r for r in records if lo <= r["m"] <= hi]
        stats = []
        for gen, field in (("rdna3", "submissions"), ("rdna4", "kernels")):
            launches = [r[f"{gen}_{field}"] for r in cases]
            pct = [r[f"{gen}_roof_pct"] for r in cases]
            n = sum(v >= 85 for v in pct)
            stats.append(
                f"{min(launches)}–{max(launches)} {field}, median {median(pct):.2f}%, {n}/{len(pct)} at 85%"
            )
        print(f"M={lo}–{hi}", *stats, sep=" | ")


def programs(isa, root=MOE):
    """Distinguish selector entries, reusable layouts and compiled instructions."""
    selector = lesson(root, 8)
    data = rows(isa)
    meta = next(data)
    assert meta["arch"] == "gfx1201"
    assert meta["modules"]["8"] == digest(selector.__file__)
    grouped = defaultdict(list)
    sites = set()
    for r in data:
        if r["index"] != 8:
            continue
        label, stage = r["label"], r["stage"]
        op, cfg = selector._PRESETS[label][stage == "down"]
        assert stage in ("gate", "down") and r["kind"] == op
        if op == "panel" and hasattr(selector, "_panel_tiles"):
            cfg = selector._panel_tiles(cfg)[r["secondary"]]
        assert json.dumps(cfg) == json.dumps(r["layout"])
        assert (label, stage, r["secondary"]) not in sites
        assert not (
            r["sgpr_spill_count"]
            or r["vgpr_spill_count"]
            or r["private_segment_fixed_size"]
        )
        sites.add((label, stage, r["secondary"]))
        complete = bool(getattr(cfg, "complete", 0))
        assert complete == bool(r["device_tickets"])
        grouped[stage, op, complete].append(r)
    assert sites == {
        (label, stage, bool(j))
        for label, plan in selector._PRESETS.items()
        for stage in ("gate", "down")
        for j in range(2 if getattr(plan[stage == "down"][1], "short", ()) else 1)
    }
    assert len(selector._PRESETS) == 70
    return [
        {
            "projection": stage,
            "method": op,
            "last_producer_finishes": complete,
            "cases": len({r["label"] for r in group}),
            "preset_entries": len(group),
            "layouts": len({json.dumps(r["layout"]) for r in group}),
            "instruction_sequences": len({r["instruction_sha256"] for r in group}),
            "min_vgpr": min(r["vgpr_count"] for r in group),
            "max_vgpr": max(r["vgpr_count"] for r in group),
        }
        for (stage, op, complete), group in sorted(grouped.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "dispatch.csv")
    parser.add_argument("--variants", type=Path, default=HERE / "variants.csv")
    args = parser.parse_args()
    data = RESULTS / "qualified.jsonl"
    grid, _ = values(
        data,
        MOE,
        [RESULTS / "calibration-first.json", RESULTS / "calibration.json"],
        RESULTS / "graph_nodes.jsonl",
    )
    results = rows(data)
    next(results)
    table = compare(grid, results)
    write_csv(args.out, table)
    write_csv(args.variants, programs(RESULTS / "presets-isa.jsonl"))
    summary(table)


if __name__ == "__main__":
    main()
