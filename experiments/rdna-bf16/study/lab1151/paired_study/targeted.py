"""Retest the two initial QSA TP1 misses with direct dense transfer and cache controls."""

import itertools
from random import Random

from review import F, R, obj, packed, save


def candidates(key):
    m, n, b, k, s, _ = map(int, key.split("/")[1:])
    assert n == 9216 and b == 640 and m in (64, 512)
    active = obj(R / "isa_base/routes.json")
    old = obj(F / "prior.valid.json")[key]
    dense = active.get(f"gfx1151/{m}/{n}/{k}/{s}")
    small = active.get(f"gfx1151/{m}/{b}/{k}/{s}")
    seen = {packed(spec) for spec in old}
    choices = []
    rng = Random(234980 + m * 31)

    def add(cfg, order):
        spec = {"config": cfg, "order": order}
        if packed(spec) in seen:
            return
        seen.add(packed(spec))
        choices.append(spec)

    if dense:
        assert dense["kernel"] == "prefetch" and small["kernel"] == "local_k"
        for order in (0, 1):
            add(dense, order)
            add(
                {**dense, "kernel": "pair_prefetch", "auxiliary": small, "group_m": 1},
                order,
            )
            for policy in (0, 3, 5, 6):
                for mode in (0, 1):
                    add(
                        {
                            **dense,
                            "kernel": "fixed_wmma",
                            "specialize": 1,
                            "right_cache_modifier": policy,
                            "store_cache": mode * 3,
                        },
                        order,
                    )
    if m == 64:
        shapes = [
            (64, 64, 64, 2, 2, 2),
            (64, 128, 64, 2, 4, 2),
            (64, 128, 64, 2, 2, 1),
            (32, 128, 128, 2, 4, 1),
            (64, 64, 128, 2, 2, 1),
            (64, 128, 32, 2, 4, 2),
        ]
    else:
        shapes = [
            (128, 128, 32, 2, 2, 1),
            (128, 128, 32, 4, 2, 2),
            (128, 128, 64, 4, 2, 1),
            (128, 128, 64, 2, 2, 2),
            (128, 64, 64, 4, 2, 2),
            (64, 128, 64, 2, 2, 2),
        ]
        for order, waves, cache in itertools.product((0, 1), (4, 8), (0, 1, 3, 6)):
            add(
                {
                    "kernel": "stage_a",
                    "tile_m": 128,
                    "tile_n": 128,
                    "stage_k": 64,
                    "waves": waves,
                    "cache": cache,
                    "store_cache": 0,
                    "schedule": 2,
                    "stages": 2,
                    "rotate": rng.choice((0, 1, 2)),
                },
                order,
            )
    while len(choices) < 96:
        bm, bn, bk, wm, wn, stages = rng.choice(shapes)
        cache = rng.choice((0, 1, 3, 5, 6))
        cfg = {
            "kernel": "fixed_wmma",
            "specialize": 1,
            "group_tile_m": bm,
            "group_tile_n": bn,
            "waves_m": wm,
            "waves_n": wn,
            "stage_k": bk,
            "stages": stages,
            "pad": -1,
            "group_m": rng.choice((1, 4, 8)),
            "schedule": rng.choice((0, 1, 1, 2, 4, 5)),
            "store_cache": rng.choice((0, 0, 3)),
            "right_cache_modifier": cache,
            "left_cache_modifier": rng.choice((0, 0, 3)),
            "rotate": rng.choice((0, 0, 1, 2)),
            "rotate_axis": 2,
        }
        if rng.randrange(3) == 0:
            period = rng.choice((2, 4, 8))
            cfg.update(
                kernel="pair_policy",
                base="fixed_wmma",
                period=period,
                resident=rng.randrange(1, period),
                phase=rng.randrange(3),
                streaming=rng.choice([x for x in (0, 1, 3, 6) if x != cache]),
            )
        add(cfg, rng.randrange(2))
    # Include the original finalists to compare under exactly the same controls.
    return choices + old


if __name__ == "__main__":
    keys = [f"gfx1151/{m}/9216/640/2048/2112/2112" for m in (64, 512)]
    plans = {k: candidates(k) for k in keys}
    save(F / "targeted.json", plans)
    print(len(plans), sum(map(len, plans.values())))
