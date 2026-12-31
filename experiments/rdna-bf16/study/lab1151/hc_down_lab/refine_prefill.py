"""Tune K rotation on the strongest exact-width N schedules for shape 155."""

import os
from collections import Counter
from dataclasses import asdict
from itertools import product

from . import asym_down, asym_plan, fold_down, isa
from .grid import PREFILL, read, records, route, save


def folded():
    # K=64 schedules lead the initial folded screen. Separate the tail
    # computation and the block order from K rotation and cache.
    for tail in (1, 2):
        for rotate in (2, 3, 5, 7):
            yield fold_down.Config(128, 16, 2, 64, tail=tail, rotate=rotate)
        for cache in (3, 6):
            yield fold_down.Config(128, 16, 2, 64, tail=tail, cache=cache, rotate=1)
        for separate, transpose in ((0, 1), (1, 0)):
            yield fold_down.Config(128, 16, 2, 64, separate, tail, transpose, 0, 1)
    # Compare the lower read count from BM64 with independent K phases.
    for n, r, wn, bk in (
        (128, 32, 4, 128),
        (128, 16, 4, 128),
        (64, 16, 2, 128),
        (64, 16, 1, 64),
    ):
        for tail, rotate in product((1, 2), (1, 3)):
            yield fold_down.Config(n, r, wn, bk, tail=tail, rotate=rotate)


def asymmetric():
    # The extra workgroup in 256+16 reads another A tile. The 128+144
    # and 112+112+48 orders avoid one or more reads of those A rows.
    for bm, bn, wm, wn, t in (
        # A 128-row tile with five groups of four waves reaches the
        # stock M=1024 wave count of 160 while covering 272 exactly.
        (128, 64, 2, 2, 16),
        (128, 64, 4, 1, 16),
        (64, 64, 4, 1, 16),
        (64, 64, 2, 2, 16),
        (64, 64, 2, 2, 80),
        (64, 96, 2, 2, 80),
        (64, 112, 4, 1, 48),
        (64, 128, 2, 2, 144),
        (32, 128, 1, 2, 144),
        (32, 96, 1, 2, 80),
        (32, 64, 2, 1, 80),
    ):
        for schedule, stages, order, rotate in (
            (1, 1, 1, 1),
            (1, 1, 1, 3),
            (1, 1, 2, 1),
            (5, 2, 1, 1),
        ):
            yield asym_down.Config(
                bm, bn, wm, wn, 64, stages, schedule, order, rotate, t
            )


def main():
    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    known = {key: a + read("asym_grid")[key] for key, a in read("prefill_grid").items()}
    plan = {route(m): [] for m in PREFILL}
    for family, options in (("fold_down", folded), ("asym_down", asymmetric)):
        rows = []
        for m in PREFILL:
            key = route(m)
            for config in options():
                spec = {"kernel": family, **asdict(config)}
                if spec in known[key]:
                    continue
                assert spec not in plan[key]
                try:
                    info = (
                        asym_plan.audit(m, config)
                        if family == "asym_down"
                        else isa.inspect(m, fold_down, config)
                    )
                except Exception:
                    print("OFFLINE FAILURE", m, spec, flush=True)
                    raise
                rows.append({"m": m, **spec, **info})
                if not info["spills"]:
                    plan[key].append(spec)
            print(
                family,
                m,
                Counter(row["spills"] for row in rows if row["m"] == m),
                flush=True,
            )
        records("refine_" + family + "_isa", rows)
    save("refine_grid", plan)


if __name__ == "__main__":
    main()
