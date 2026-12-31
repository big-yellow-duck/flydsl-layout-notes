"""Target missing wide low-batch dot schedules, holding out the fastest two controls."""

import argparse
import csv
import json

from .grid import ROOT, SMALL, read, route, save


def raw(m):
    # K = 32 independent 32-lane reads of eight BF16 per lane.
    # W/J of 2 or 4 preserves at least 544 waves over all 272 columns.
    for j, w in ((4, 8), (4, 16), (8, 16), (8, 32)):
        if j == 8 and m > 3 and w == 16:
            continue
        for cache in (0, 6):
            yield {
                "kernel": "row_dot",
                "cols": j,
                "waves": w,
                "lanes": 32,
                "unroll": 32 // w,
                "cache": cache,
                "rotate": 0,
                "reduction": 2,
                "hot": 0,
                "chains": 1,
                "store_cache": 0,
            }
        if w <= 16:
            yield {
                "kernel": "stripe",
                "cols": j,
                "waves": w,
                "parallel": 1,
                "chains": 1,
                "cache": 6,
                "hot": 0,
                "hot_cache": 3,
                "rotate": 0,
                "store_cache": 0,
            }
            yield {
                "kernel": "packed",
                "cols": j,
                "waves": w,
                "cache": 6,
                "chains": 1,
                "fold": 1,
                "fixed_k": 1,
                "rotate": 0,
            }
    if m in (3, 5):
        for w in (8, 16):
            yield {
                "kernel": "packed",
                "cols": 2,
                "waves": w,
                "cache": 6,
                "chains": 1,
                "fold": 1,
                "fixed_k": 1,
                "rotate": 0,
            }


def screen():
    with (ROOT / "extra_isa.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "low_screen.csv").open() as f:
        baseline = list(csv.DictReader(f))
    prior = read("low_extra_raw")
    with (ROOT / "prior_isa.csv").open() as f:
        history = list(csv.DictReader(f))
    grid = {}
    for m in SMALL:
        key = route(m)
        ctrls = sorted(
            (
                v
                for v in baseline
                if v["m"] == str(m)
                and v["family"] != "stock"
                and float(v["max_rel_fp"]) < 0.003
            ),
            key=lambda v: -float(v["saved_pct"]),
        )
        table = [json.loads(v["spec"]) for v in ctrls[:2]]
        assert len(table) == 2
        seen = {v["digest"] for v in history if v["key"] == key}
        additions = [v for v in rows if v["key"] == key]
        assert [json.loads(v["spec"]) for v in additions] == prior[key]
        for v in additions:
            if any(
                int(v[k])
                for k in (
                    "private_segment_fixed_size",
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "scratch",
                )
            ):
                continue
            if v["digest"] in seen:
                continue
            table.append(json.loads(v["spec"]))
            seen.add(v["digest"])
        grid[key] = table
        print(m, len(table) - 2, "new binaries")
    save("extra_grid", grid)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screen", action="store_true")
    if p.parse_args().screen:
        screen()
    else:
        base = read("low_grid")
        new = {route(m): [s for s in raw(m) if s not in base[route(m)]] for m in SMALL}
        print({k: len(v) for k, v in new.items()})
        save("low_extra_raw", new)
