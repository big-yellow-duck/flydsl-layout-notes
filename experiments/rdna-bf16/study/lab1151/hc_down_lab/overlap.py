"""Transfer three ordinary HC prefill tile winners to nearby real activations."""

import argparse
import csv
import json
import os

from .grid import ROOT, read, route, save

TARGETS = (512, 1024, 1856, 2048)


def pool():
    reference = read("width_hold")[route(2048)]["current"]
    assert tuple(
        reference[k]
        for k in (
            "group_tile_m",
            "group_tile_n",
            "stage_k",
            "waves_m",
            "waves_n",
            "stages",
            "rotate",
            "schedule",
            "group_m",
            "group_n",
        )
    ) == (48, 144, 64, 1, 3, 1, 1, 8, 4, -2)
    for bm, bn, wm, wn, st in (
        (48, 144, 1, 3, 1),
        (48, 144, 1, 3, 2),
        (96, 144, 2, 3, 1),
        (96, 144, 2, 3, 2),
        (96, 96, 2, 2, 1),
        (96, 96, 2, 2, 2),
    ):
        yield dict(
            reference,
            group_tile_m=bm,
            group_tile_n=bn,
            waves_m=wm,
            waves_n=wn,
            stages=st,
        )
    for change in (
        {"rotate": 3},
        {"rotate": 5},
        {"specialize": 2},
        {"group_m": -4},
        {"right_cache_modifier": 3},
    ):
        yield dict(reference, **change)


def main():
    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    from lab1151 import isa

    cases = {route(m): list(pool()) for m in TARGETS}
    save("overlap_raw", cases)
    isa.main([ROOT / "overlap_raw.json"], ROOT / "overlap_isa.csv")
    keep = {k: [] for k in cases}
    seen = set()
    with (ROOT / "overlap_isa.csv").open() as f:
        for row in csv.DictReader(f):
            key, s = row["key"], json.loads(row["spec"])
            assert (
                s in cases[key] and row["part"] == "0" and row["wavefront_size"] == "32"
            )
            if any(
                int(row[k])
                for k in (
                    "scratch",
                    "private_segment_fixed_size",
                    "sgpr_spill_count",
                    "vgpr_spill_count",
                )
            ):
                continue
            item = (key, row["digest"])
            if item not in seen:
                keep[key].append(s)
                seen.add(item)
    for key, opts in keep.items():
        assert opts[0] == cases[key][0]
        print(key, len(opts), "/", len(cases[key]))
    save("overlap_grid", keep)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true", required=True)
    p.parse_args()
    main()
