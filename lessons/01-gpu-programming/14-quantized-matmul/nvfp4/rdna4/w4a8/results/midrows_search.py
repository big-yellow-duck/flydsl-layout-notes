"""Summarize the M=33–64 search and paired BF16 layer replays."""

import csv
import gzip
import json
from collections import defaultdict
from statistics import geometric_mean, median

from catalog import HERE, PROJECTIONS

SCREENS = {
    "a": "Wider LDS stores",
    "b": "LDS swizzle",
    "c": "48-row tile",
    "d": "Larger groups and panels",
    "e": "K start offset",
    "q": "Activation reduction",
    "f": "48-row finalists",
    "g": "48-row widths and depths",
    "h": "64-row unrolling",
    "i": "64-row wave grids",
    "j": "48-row boundary check",
    "k": "64-row boundary check",
    "l": "K stage near N=14784",
    "m": "Cache and padding at N=8192",
}


def paired(after, before):
    assert len(after) == len(before) and min(after + before) > 0
    return median(x / y for x, y in zip(after, before, strict=True))


def trials(screen):
    controls = {}
    for row in screen["rows"]:
        gpu = row["gpu"]
        if row["i"] < 0:
            controls[gpu] = row
            continue
        ref = controls[gpu]
        meta = screen["builds"][row["i"]]
        assert meta["ok"]
        assert all(row[k] == ref[k] for k in ("m", "n", "k"))
        yield paired(row["times"], ref["times"])


def measurements(run, devices):
    checked = {}
    for audit in run["extra_isa"]:
        assert not any(
            audit[k]
            for k in (
                "sgpr_spill_count",
                "vgpr_spill_count",
                "private_segment_fixed_size",
                "scratch_ops",
            )
        )
        checked[audit["m"], audit["n"], audit["k"]] = audit["config"]
    groups = defaultdict(list)
    for r in run["repeats"]:
        m, n, k = r["m"], r["n"], r["k"]
        assert r["relative_l2"][0] == r["relative_l2"][1] < 0.005
        assert r["rotation"] * n * k * 9 // 16 >= 128 * 2**20
        assert r["catalog"] == ((n, k) in PROJECTIONS)
        assert r["config"] == checked.get(
            (48 if m <= 48 else 64, n, k), checked.get((48, n, k))
        )
        assert r["previous"]["split_k"] == r["config"]["split_k"]
        if r["previous"] != r["config"]:
            assert r["config"]["group_tile_m"] == (48 if m <= 48 else 64)
            assert r["config"]["waves_per_group_m"] == 1
            assert r["config"]["waves_per_group_n"] == 4
            assert m <= 48 or not r["catalog"]
        assert len(r["after_layer"]) == 13
        groups[r["m"], r["n"], r["k"]].append(r)
    projections = {(n, k) for _, n, k in checked}
    model = {(n, k) for n, k in PROJECTIONS if n > 1024}
    assert model <= projections and len(projections) == 51
    expected = {
        (m, n, k)
        for n, k in projections
        for m in (
            (*range(33, 49), 49, 56, 64)
            if (n, k) in model
            else (33, 40, 48, 49, 56, 64)
        )
    }
    assert groups.keys() == expected
    for (m, n, k), rows in sorted(groups.items()):
        assert {(r["gpu"], r["reverse"]) for r in rows} == {
            (g, order) for g in (0, 1) for order in (True, False)
        }
        assert len(rows) == 4
        ratios, ideal, old, new, gaps = [], [], [], [], []
        payload = n * k * 9 // 16 + 4 + 2 * m * (n + k)
        flops = 2 * m * n * k
        for r in rows:
            dev = devices[str(r["gpu"])]
            bw = max(t["gbps"] for t in dev["samples"])
            loop = next(float(t["tflops"]) for t in dev["loops"] if t["mode"] == "both")
            fused = max(payload / (bw * 1e3), flops / (loop * 1e6))
            before, after = r["previous_layer"], r["after_layer"]
            ratios.append(paired(after, before))
            ideal.append(100 * max(payload / 640e3, flops / 383e6) / median(after))
            old.append(100 * fused / median(before))
            new.append(100 * fused / median(after))
            gaps.append(max(0, median(after) - fused / 0.85))
        yield {
            "m": m,
            "n": n,
            "k": k,
            "catalog": r["catalog"],
            "changed": r["previous"] != r["config"],
            "previous_us": median(median(t["previous_layer"]) for t in rows),
            "after_us": median(median(t["after_layer"]) for t in rows),
            "ratio": median(ratios),
            "ideal": median(ideal),
            "old": median(old),
            "new": median(new),
            "gap": median(gaps),
        }


def comparison(rows):
    values = [r["ratio"] for r in rows]
    return (
        f"{sum(x < 1 for x in values)}/{len(values)} | "
        f"{geometric_mean(values) - 1:+.2%} | {max(values) - 1:+.2%} | "
        f"{median(r['ideal'] for r in rows):.1f}% | "
        f"{median(r['old'] for r in rows):.1f}% → {median(r['new'] for r in rows):.1f}%"
    )


def main():
    with gzip.open(HERE / "gfx1201-vllm-midrows-search.json.gz") as f:
        data = json.load(f)
    with gzip.open(HERE / "gfx1201-vllm-initial.json.gz") as f:
        devices = json.load(f)["devices"]
    lines = [
        "# R9700 · M=33–64 tile trials",
        "",
        "[Selector comparison](midrows.md) · [All 527 shapes](gfx1201-vllm-midrows-trials.csv) · [Raw graph timings and ISA](gfx1201-vllm-midrows-search.json.gz)",
        "",
        "Each comparison is one candidate against the previous schedule at the same M, N and K. Candidates with scratch use were excluded before timing. A negative time change means faster.",
        "",
        "| FlyDSL | Sweep | Builds | Rejected | Faster / timed | Geomean time change |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for version, run in data.items():
        for name, batch in run["screens"].items():
            builds = batch["builds"]
            values = list(trials(batch))
            lines.append(
                f"| {version} | {name} · {SCREENS[name]} | {len(builds)} | "
                f"{sum(not r['ok'] for r in builds)} | {sum(x < 1 for x in values)}/{len(values)} | {geometric_mean(values) - 1:+.2%} |"
            )
    output = []
    for version, run in data.items():
        lines += [
            "",
            f"## FlyDSL {version} · Independent repeats",
            "",
            "Each shape has four trials, one per GPU and capture order. Take the median paired ratio per trial, then the median across trials. Roofline percentages use the median across trials and shapes. The first 17 projections come from the model catalog. The rest test selector boundaries. Only changed schedules contribute to the first three rows. All 17 model projections keep their 64-row schedules.",
            "",
            "| Projection or subset | M | Faster / tested | Geomean time change | Worst change | Ideal | Fused, previous → new |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        all_rows = list(measurements(run, devices))
        for t in all_rows:
            m, n, k = t["m"], t["n"], t["k"]
            output.append(
                {
                    "flydsl": version,
                    "projection": PROJECTIONS.get((n, k), "Boundary"),
                    "m": m,
                    "n": n,
                    "k": k,
                    "changed": t["changed"],
                    "previous_us": round(t["previous_us"], 5),
                    "after_us": round(t["after_us"], 5),
                    "paired_time_change_pct": round(100 * (t["ratio"] - 1), 4),
                    "after_ideal_pct": round(t["ideal"], 4),
                    "previous_fused_pct": round(t["old"], 4),
                    "after_fused_pct": round(t["new"], 4),
                    "us_to_85_fused": round(t["gap"], 5),
                }
            )
        for catalog, label in [(True, "Model widths"), (False, "Boundary widths")]:
            for short, group in [(True, "33–48"), (False, "49–64")]:
                part = [
                    r
                    for r in all_rows
                    if r["catalog"] == catalog
                    and (r["m"] <= 48) == short
                    and r["changed"]
                ]
                if part:
                    lines.append(f"| {label} | {group} | {comparison(part)} |")
        controls = [r for r in all_rows if not r["changed"]]
        lines.append(f"| Unchanged controls | All | {comparison(controls)} |")
        by_width = defaultdict(list)
        for r in all_rows:
            by_width[not r["catalog"], r["n"], r["k"], r["m"] > 48].append(r)
        for (_, n, k, tall), part in sorted(by_width.items()):
            assert len({r["changed"] for r in part}) == 1
            label = f"{n} × {k}" + ("" if part[0]["changed"] else " (control)")
            lines.append(
                f"| {label} | {'49–64' if tall else '33–48'} | {comparison(part)} |"
            )
    with (HERE / "gfx1201-vllm-midrows-trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    (HERE / "midrows-trials.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
