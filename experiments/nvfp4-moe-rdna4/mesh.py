"""Combine addresses, K schedules and output instructions around measured tiles."""

import argparse
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from common import RESULTS, SHAPES, append, digest
from compile_panels import compile_one, initialize
from confirm import decisions
from extensions import BANDS, OUTPUT, PROMPTS
from panels import valid
from rank import projections
from tune import rows

EPILOGUE = (127 << 47) | 256
HINTS = 511 << 27
TRIM = 15 << 55
STUDIES = ("partial", "epilogue", "duo", "delay", "geometry", "core", "wide")


def mix(shape, gate, base, incumbent, seed):
    """Cross only compatible features. Preserve the base tile's operand order."""
    h, i, _, top = shape
    n, k = (i, h) if gate else (h, i)
    bm, bn, bk, gm, gn, original, u = base
    f = original & ~(BANDS | OUTPUT)
    if len(incumbent) == 7:
        other = incumbent[5]
    else:
        other = (71 if gate else 68) << 47
    rows_mode = other & TRIM
    if f & 64:
        rows_mode = 0
    if f >> 59 or (u >> 3) or gm == 16:
        rows_mode &= 3 << 55
    f = (f & ~EPILOGUE) | (other & EPILOGUE)
    variants = [
        (f, u),
        (f | 4096, u),
        ((f & ~HINTS) | (other & HINTS), u),
        ((f & ~TRIM) | rows_mode, u),
        (f ^ 256, u),
        (f ^ (1 << 50), u),
        (f ^ (1 << 51), u),
        (f ^ (1 << 49), u),
        (f ^ (1 << 53), u),
    ]
    if gate:
        variants += [(f ^ (1 << 47), u), (f ^ (1 << 48), u)]
    if not f & 64:
        for a, b, c in ((0, 1, 5), (0, 5, 1), (0, 5, 5), (1, 5, 1), (5, 5, 5)):
            hints = (a | (b << 3) | (c << 6)) << 27
            variants.append(((f & ~HINTS) | hints, u))
    if not (f >> 59 or u >> 3):
        variants += [(f ^ 2, u), (f ^ 8, u)]
        if not f & (1 | 128):
            variants.append((f ^ 2048, u))
            if not f & 2048:
                variants.append((f ^ 1, u))
    # Hold each mode out in turn and also examine combinations. Use the
    # same random stream each time a geometry is regenerated.
    rng = random.Random(seed)
    for _ in range(12):
        mode = rng.choice((0, 4, 8, 12, 16, 20, 28, 64, 68, 76, 84, 92))
        if gate:
            mode |= rng.randrange(4)
            if top == 8:
                mode |= rng.choice((0, 32))
        mask = rng.choice((0, 256)) | (mode << 47)
        fl = (f & ~EPILOGUE) | mask
        fl = (fl & ~TRIM) | rng.choice((rows_mode, f & TRIM))
        fl = (fl & ~(3 << 9)) | (rng.randrange(3) << 9)
        if not fl & 64:
            hints = rng.choice((0, 8, 40, 72, 104, 320, 360, 365))
            fl = (fl & ~HINTS) | (hints << 27)
        variants.append((fl, u))
    for flags, unroll in variants:
        if flags & 64 and (flags >> 55) % 4 == 1:
            continue
        tile = bm, bn, bk, gm, gn, flags, unroll
        if valid(gate, n, k, tile):
            yield tile


def bases(table, screens, model, gate):
    side = "gate" if gate else "down"
    tiles, seen = [], set()
    for rank in (0, 1, 2):
        for m in (512, 8192, 1024, 4096, 2048, 256):
            target = table[model, m][1][int(not gate)]
            for source in ("partial", "epilogue", "delay", "duo", "other"):
                queue = screens[source].get((model, m, side), [])
                choices = {}
                for cfg in queue:
                    dims = cfg[:5]
                    choices.setdefault(dims, cfg)
                if len(choices) <= rank:
                    continue
                tile = list(choices.values())[rank]
                identity = tile[:5], tile[5] >> 59, tile[6] >> 3
                if identity not in seen:
                    tiles.append((tile, target))
                    seen.add(identity)
            if len(tiles) >= 20:
                return tiles[:20]
    return tiles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=RESULTS / "ninth.jsonl")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    paths = {k: RESULTS / f"{k}.jsonl" for k in STUDIES}
    header = {
        "source": digest(args.source),
        "driver": digest(__file__),
        "kind": "mesh",
        "base": digest(args.base),
        "studies": {k: digest(v) for k, v in paths.items()},
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["stage"] == "gate", tuple(r["config"])) for r in data}
    else:
        append(args.out, header)
    table = decisions(args.base)
    ranked = {k: projections([paths[k]]) for k in STUDIES[:4]}
    ranked["other"] = projections([paths[k] for k in STUDIES[4:]])
    todo = {}
    for model, shape in SHAPES.items():
        for gate in (True, False):
            role = "gate" if gate else "down"
            tested = {
                tile
                for screen in ranked.values()
                for m in PROMPTS
                for tile in screen.get((model, m, role), [])
            }
            for j, (base, target) in enumerate(bases(table, ranked, model, gate)):
                for tile in mix(shape, gate, base, target, 718 + j):
                    key = model, gate, tile
                    if tile not in tested and key not in done:
                        todo[key] = None
    print(len(todo), "pending", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize,
        initargs=(args.source,),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        for j, item in enumerate(pool.map(compile_one, todo)):
            append(args.out, item)
            if j % 40 == 0:
                print(j, item["model"], item["stage"], item["vgpr_count"], flush=True)


if __name__ == "__main__":
    main()
