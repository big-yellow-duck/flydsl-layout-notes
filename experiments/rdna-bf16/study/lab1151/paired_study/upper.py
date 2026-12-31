"""Use full-K pair schedules that match both measured large-M K16 offsets."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab1100.rdna_linear.paired import prepare
from native_plans import read, widths
from nominate import PAIRS, F, packed, write


def tile_signature(r):
    if r["mixed_cols"] or "-1" in r["hist"]:
        return None
    if not r["mixed_rows"]:
        if r["rotated"] != [0, 0]:
            return None
        cols = r["n"] // 16
        return [(r["starts"] * cols)[:cols]] * ((r["m"] + 15) // 16)
    tiles = r.get("tile_starts")
    return tiles if tiles and all(min(row) >= 0 for row in tiles) else None


def fit_mixed(shape, records, extra=False):
    # A common local grid index can advance along columns for the main and
    # along rows for a single-tile auxiliary. Match both observed signatures.
    m, n, b, *_ = shape
    matrices = [tile_signature(r) for r in records]
    if not all(matrices):
        return []
    options = []
    for bm in (16, 32, 64, 128):
        rows = (m + bm - 1) // bm
        for bn in (96,) if extra else (16, 32, 64, 128):
            if n % bn or (b >= bn and b % bn):
                continue
            anchors = {}
            legal = True
            for width, tiles in zip((n, b), matrices, strict=True):
                cols = (width + bn - 1) // bn
                for i, row in enumerate(tiles):
                    for j, start in enumerate(row):
                        key = (16 * i // bm, 16 * j // bn, cols)
                        if anchors.setdefault(key, start) != start:
                            legal = False
                            break
                    if not legal:
                        break
            if not legal:
                continue
            for gm in (1, 2, 3, 4, 6, 8, 16, 32):
                if rows % gm:
                    continue
                for axis in (0, 1, 3):
                    if axis == 1 and gm != 1:
                        continue
                    for bk in (32, 64, 128, 256):
                        for shift in range(1, 9):
                            for (row, col, cols), start in anchors.items():
                                idx = (row // gm) * gm * cols + col * gm + row % gm
                                unit = (
                                    row
                                    if axis == 1
                                    else (idx // 32 if axis == 3 else idx)
                                )
                                if (unit * shift * (bk // 16)) % 128 != start:
                                    break
                            else:
                                options.append((bm, bn, bk, gm, axis, shift))
    return options


def mixed_candidates(shape, records, limit, extra=False):
    pool = fit_mixed(shape, records, extra)
    if not pool:
        return []
    rng = Random(382491 + shape[0] * 331 + shape[1])
    specs = []
    for _ in range(240):
        bm, bn, bk, gm, axis, shift = rng.choice(pool)
        config = {
            "kernel": "fixed_wmma",
            "specialize": 1,
            "group_tile_m": bm,
            "group_tile_n": bn,
            "stage_k": bk,
            "waves_m": rng.choice([w for w in (1, 2, 4) if bm % (16 * w) == 0]),
            "waves_n": rng.choice([w for w in (1, 2, 4) if bn % (16 * w) == 0]),
            "pad": -1,
            "group_m": gm,
            "right_cache_modifier": rng.choice((0, 1, 3, 5, 6)),
            "stages": rng.choice((1, 1, 2)),
            "rotate_axis": axis,
            "rotate": shift,
            "direct": rng.choice([0, 0, 1, 3]),
            "store_cache": rng.choice([0, 3]),
            "schedule": rng.choice([0, 1, 1, 2, 4, 5]),
        }
        spec = {"order": rng.randrange(2), "config": config}
        try:
            prepare(shape, spec)
        except (TypeError, ValueError, KeyError):
            continue
        if spec not in specs:
            specs.append(spec)
        if len(specs) == limit:
            break
    return specs


def generate(shape, signatures, limit):
    m, n, b, *_ = shape
    main, aux = signatures
    if not main or not aux:
        return []
    viable = list(widths(main, aux))
    if not viable:
        return []
    rng = Random(660251 + m * 779 + n)
    seen = set()
    pool = defaultdict(list)

    def add(config, order):
        spec = {"order": order, "config": config}
        code = packed(spec)
        if code in seen:
            return
        try:
            prepare(shape, spec)
        except (TypeError, ValueError, KeyError):
            return
        seen.add(code)
        pool[config["kernel"]].append(spec)

    for i in range(160):
        bn, bk, shift = rng.choice(viable)
        if bn > b and b == 640:
            continue
        bm = min(128, 1 << (m - 1).bit_length())
        if i % 4 == 1 and m > 32:
            bm //= 2
        wm = rng.choice([w for w in (1, 2, 4) if bm % (16 * w) == 0])
        wn = rng.choice([w for w in (1, 2, 4) if bn % (16 * w) == 0])
        order = rng.randrange(2)
        cache = rng.choice([0, 1, 3, 5, 6])
        stages = rng.choice([1, 1, 2])
        add(
            {
                "kernel": "fixed_wmma",
                "specialize": 1,
                "group_tile_m": bm,
                "group_tile_n": bn,
                "stage_k": bk,
                "waves_m": wm,
                "waves_n": wn,
                "pad": -1,
                "group_m": rng.choice([1, 4, 8]),
                "right_cache_modifier": cache,
                "stages": stages,
                "rotate_axis": 2,
                "rotate": shift,
                "direct": rng.choice([0, 0, 1, 3]),
                "store_cache": rng.choice([0, 3]),
                "schedule": rng.choice([0, 1, 1, 2, 4, 5]),
            },
            order,
        )
        if (bm >= m or not shift) and shift <= 4:
            add(
                {
                    "kernel": "stage_a",
                    "tile_m": bm,
                    "tile_n": bn,
                    "stage_k": bk,
                    "waves": wn,
                    "cache": cache,
                    "schedule": i % 3,
                    "stages": stages,
                    "rotate": shift,
                    "store_cache": 0,
                },
                order,
            )
        if m <= 64 and bn <= 64:
            add(
                {
                    "kernel": "pair_lane",
                    "tile_m": bm,
                    "tile_n": bn,
                    "stage_k": bk,
                    "waves": wn,
                    "pack": rng.choice([0, 2, 3]),
                    "move": rng.randrange(4),
                    "cache": cache,
                    "rotate": shift,
                    "schedule": i % 3,
                    "layout": 0,
                    "store_cache": 0,
                    "act": 0,
                },
                order,
            )
        if len(seen) >= 5 * limit:
            break
    result = []
    while len(result) < limit and any(pool.values()):
        for name in ("fixed_wmma", "stage_a", "fixed_wmma", "pair_lane"):
            if pool[name] and len(result) < limit:
                result.append(pool[name].pop(0))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--limit", type=int, default=16)
    p.add_argument("--extra", action="store_true")
    a = p.parse_args()
    measured = read(F / "upper_tree.jsonl")
    raw = {
        (r["m"], r["sid"]): r
        for r in map(json.loads, (F / "upper_tree.jsonl").read_text().splitlines())
    }
    assert len(raw) == 63
    plans = {}
    for group in PAIRS.values():
        for m in (24, 32, 40, 48, 56, 64, 128, 256, 512):
            for (n, b), ids in group.items():
                shape = (m, n, b, 2048, 2112, 2112)
                signatures = tuple(measured.get((m, sid)) for sid in ids)
                opts = [] if a.extra else generate(shape, signatures, a.limit)
                if not opts:
                    records = [raw[m, sid] for sid in ids]
                    if any(r["mixed_rows"] for r in records):
                        opts = mixed_candidates(shape, records, a.limit, a.extra)
                key = "gfx1151/" + "/".join(map(str, shape))
                if opts:
                    plans[key] = opts
                else:
                    print("separate or unclassified offsets", key)
    print(len(plans), "keys", sum(map(len, plans.values())), "candidates")
    if plans:
        write(F / f"{a.name}.json", plans)


if __name__ == "__main__":
    main()
