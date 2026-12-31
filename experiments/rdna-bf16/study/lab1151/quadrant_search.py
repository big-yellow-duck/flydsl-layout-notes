"""Reproducible register rolling WMMA discovery and cross-shape transfer.

The geometry iterator is standalone so remote labs can drive their own harness.
Use the small validation plan before supplying timings.
"""

import argparse
from collections import defaultdict
import json
from itertools import product
from random import Random


# CTA (M,N,K), wave layout (M,N), LDS banks.
TILES = [
    (128, 128, 32, 2, 2, 1),
    (128, 128, 32, 2, 2, 2),
    (128, 256, 32, 2, 4, 2),
    (256, 128, 32, 4, 2, 2),
    (128, 128, 64, 4, 2, 1),
    (128, 128, 64, 4, 2, 2),
    (128, 256, 32, 2, 4, 1),
    (256, 128, 32, 4, 2, 1),
    (128, 128, 64, 2, 4, 1),
    (128, 128, 64, 2, 4, 2),
    (128, 128, 64, 2, 2, 1),
    (128, 128, 64, 2, 2, 2),
    (64, 128, 64, 2, 2, 2),
    (128, 64, 64, 2, 2, 2),
    (128, 128, 32, 4, 2, 1),
    (128, 128, 32, 2, 4, 1),
    (64, 128, 32, 1, 2, 1),
    (128, 64, 32, 2, 1, 1),
    (128, 128, 32, 4, 4, 2),
    (256, 256, 32, 4, 4, 1),
    (128, 256, 64, 2, 4, 1),
    (256, 128, 64, 4, 2, 1),
    (128, 128, 128, 4, 2, 1),
    (128, 128, 128, 2, 4, 1),
]


def candidate(
    tile, order, late, *, group=8, bc=1, ac=0, cc=3, rotation=0, specialize=0
):
    bm, bn, bk, wm, wn, banks = tile
    return dict(
        kernel="quadrant",
        group_tile_m=bm,
        group_tile_n=bn,
        stage_k=bk,
        waves_m=wm,
        waves_n=wn,
        stages=banks,
        group_m=group,
        right_cache_modifier=bc,
        left_cache_modifier=ac,
        store_cache=cc,
        rotate=rotation,
        schedule=order,
        prefetch=late,
        specialize=specialize,
    )


def space(m, n, k, pitch, *, arch="gfx1151", budget=150, seed=150643):
    """Return at most budget distinct valid launches on M,N,K; priority first."""
    if not m or n % 8 or not k:
        return []
    tiles = [t for t in TILES if m % t[0] == 0 and k % (t[2] * t[5]) == 0]
    if not tiles:
        return []
    orders = [
        (0, 0),
        (3, 0),
        (0, 2),
        (4, 1),
        (2, 2),
        (1, 0),
        (0, 1),
        (3, 2),
        (4, 0),
        (3, 1),
        (4, 2),
        (1, 1),
        (2, 1),
        (1, 2),
        (2, 0),
    ]
    modes = [(8, 1, 0, 0), (8, 6, 1, 1), (-4, 3, 0, 2), (-8, 1, 1, 0), (2, 6, 0, 1)]
    if arch == "gfx1151":
        modes[0] = (-4 if m <= 128 else 8, 6 if m <= 128 else 1, 0, 0)
    if arch == "gfx1201":
        modes[0] = (8, 3, 0, 0)
    # Keep a core of shared binaries for transfer between layouts. Address,
    # K and tile traversal choices still require separate timed confirmations.
    rng = Random(seed + int(m < 256) + int(n % 128 != 0) * 11 + int(pitch == k) * 223)
    out = []

    def add(tile, op, mode):
        o, late = op
        group, bc, rot, static = mode
        v = candidate(
            tile, o, late, group=group, bc=bc, rotation=rot, specialize=static
        )
        if v not in out:
            out.append(v)

    for tile in tiles[:10]:
        add(tile, orders[0], modes[0])
    for tile in tiles[:8]:
        add(tile, orders[1], modes[0])
        add(tile, orders[2], modes[1])
    for axis in range(0, len(orders), 3):
        section = list(product(tiles, orders[axis : axis + 3], modes[:3]))
        rng.shuffle(section)
        for tile, op, mode in section:
            if len(out) >= budget:
                return out[:budget]
            add(tile, op, mode)
    return out[:budget]


def generate():
    from plans import dump
    from prepare import shapes

    # Power-of-two and odd-row pitches, one and two LDS stages, M and N tails.
    raw = {}
    for sid, m, count in (
        (4, 128, 88),
        (4, 256, 88),
        (4, 512, 40),
        (128, 256, 60),
        (143, 512, 52),
        (127, 128, 32),
        (109, 512, 132),
        (109, 2048, 80),
        (110, 256, 96),
        (24, 512, 100),
        (111, 8192, 48),
        (141, 512, 60),
        (126, 512, 60),
    ):
        row = shapes[sid]
        n, k = int(row["n"]), int(row["k"])
        for s in (
            [k, k + 64]
            if k % 1024 == 0 and sid == 4
            else [k + (64 if k % 1024 == 0 else 0)]
        ):
            key = f"gfx1151/{m}/{n}/{k}/{s}"
            group = space(m, n, k, s, budget=count)
            if group:
                raw[key] = group
    dump("quadrant_raw", raw)


def other_orders():
    """Cover alternate traversal and barrier policies on the viable ISA set."""
    import csv
    from plans import runs, dump

    with (runs / "isa_quadrant.csv").open() as f:
        cases = defaultdict(dict)
        for row in csv.DictReader(f):
            if any(
                int(row[k])
                for k in (
                    "scratch",
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "private_segment_fixed_size",
                )
            ):
                continue
            cfg = json.loads(row["spec"])
            geom = tuple(
                cfg[k]
                for k in (
                    "group_tile_m",
                    "group_tile_n",
                    "stage_k",
                    "waves_m",
                    "waves_n",
                    "stages",
                )
            )
            sig = (int(row["vgpr_count"]), int(row["instructions"]))
            vals = cases[row["key"]]
            if geom not in vals or vals[geom][0] > sig:
                vals[geom] = (sig, cfg)
    table = {}
    for key, geoms in cases.items():
        choices = []
        for tile in TILES:
            if tile not in geoms:
                continue
            _, c = geoms[tile]
            for order in (1, 2, 4):
                for late in (0, 2):
                    choices.append(dict(c, schedule=order, prefetch=late))
        table[key] = choices[:54]
    dump("quad_order_raw", table)


def transfer():
    from plans import runs, rows, dump
    from prepare import dims

    wins = defaultdict(dict)
    tags = ["quadrant"]
    if (runs / "quad_order.jsonl").exists():
        extra = list(rows(["quad_order"]))
        if {r["route"] for r in extra} == json.loads(
            (runs / "quad_order_grid.json").read_bytes()
        ).keys():
            tags.append("quad_order")
    for r in rows(tags):
        key = r["route"]
        m, n, k, p = dims(key)
        refs = {v["group"]: v["us"] for v in r["results"] if v["spec"] == "vllm"}
        opts = sorted(
            (
                v
                for v in r["results"]
                if isinstance(v["spec"], dict) and v["spec"]["kernel"] == "quadrant"
            ),
            key=lambda v: v["us"] / refs[v["group"]],
        )
        if not opts:
            continue
        for v in opts[:4]:
            ratio = v["us"] / refs[v["group"]]
            if ratio > 1.035:
                continue
            wins[(m, k, p, n % 128 == 0)][json.dumps(v["spec"], sort_keys=True)] = ratio
    results = {}
    for key in (
        json.loads((runs / "long_grid.json").read_text()).keys()
        | json.loads((runs / "longhead_grid.json").read_text()).keys()
        | json.loads((runs / "dense_grid.json").read_text()).keys()
    ):
        m, n, k, p = dims(key)
        if m < 128 or n < 1024 or m % 64 or m > 512 and n > 32768:
            continue
        ordered = {}
        for (rm, rk, rp, even), opts in wins.items():
            for spec, ratio in opts.items():
                cfg = json.loads(spec)
                if m % cfg["group_tile_m"] or k % (cfg["stage_k"] * cfg["stages"]):
                    continue
                score = (
                    ratio
                    + 0.04 * (rk != k)
                    + 0.02 * ((p == k) != (rp == rk))
                    + 0.02 * (even != (n % 128 == 0))
                    + 0.04 * ((rm <= 256) != (m <= 256))
                )
                ordered[spec] = min(ordered.get(spec, 1e4), score)
        if ordered:
            results[key] = [
                json.loads(c)
                for c in sorted(ordered, key=lambda c: (ordered[c], c))[:3]
            ]
    dump("quad_more_raw", dict(sorted(results.items())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prune", action="store_true")
    ap.add_argument("--transfer", action="store_true")
    ap.add_argument("--orders", action="store_true")
    opt = ap.parse_args()
    if opt.prune:
        from addons import prune

        prune(
            "quad_order" if opt.orders else "quad_more" if opt.transfer else "quadrant"
        )
    elif opt.orders:
        other_orders()
    elif opt.transfer:
        transfer()
    else:
        generate()
