"""Explicit BF16 -> FP32 target unembedding schedules for Inkling 2."""

import argparse, json, statistics
from pathlib import Path

SIZES = {
    127: (100512, 2304),
    128: (201024, 2304),
    142: (100512, 4608),
    143: (201024, 4608),
}
ROWS = (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512)


def search(arch, m, n, k):
    rdna4 = arch == "gfx1201"
    lines = [5, 1, 0] if rdna4 else [6, 0, 1]
    main = lines[0]
    if m <= 8:
        for cache in lines:
            for cols, waves, unroll, chains in [
                (1, 4, 2, 1),
                (2, 1, 1, 2),
                (2, 4, 2, 2),
            ]:
                yield dict(
                    kernel="head_dot",
                    lanes=32,
                    unroll=unroll,
                    cols=cols,
                    waves=waves,
                    chains=chains,
                    packed=int(cols > 1),
                    cache=cache,
                    store_cache=0,
                )
            for waves, cols, rotate, chains in [
                (1, 1, 1, 1),
                (3, 1, 0, 2),
                (3, 2, 1, 1),
                (9, 1, 0, 1),
            ]:
                yield dict(
                    kernel="head_packed",
                    waves=waves,
                    cols=cols,
                    chains=chains,
                    cache=cache,
                    fold=int(waves == 1),
                    fixed_k=1,
                    rotate=rotate,
                )
        for c in [1, 2]:
            yield dict(
                kernel="head_packed",
                waves=3,
                cols=c,
                chains=2,
                cache=main,
                fold=0,
                fixed_k=1,
                rotate=1,
            )
        if m <= 4:
            for ww in (1, 3):
                yield dict(
                    kernel="head_packed",
                    waves=ww,
                    cols=4,
                    chains=1,
                    cache=main,
                    fold=0,
                    fixed_k=1,
                    rotate=0,
                )
        if k == 4608:
            for ww in (2, 6):
                yield dict(
                    kernel="head_packed",
                    waves=ww,
                    cols=1,
                    chains=2,
                    cache=main,
                    fold=0,
                    fixed_k=1,
                    rotate=1,
                )
    configs = []
    if m <= 32:
        # RDNA 4 likes the two-stage narrow tile, GFX11 often benefits from
        # skewing the row-group's first K block.
        for bk in (128, 256):
            for cache in [main, lines[1]]:
                configs.extend(
                    [
                        (16, 32, bk, 1, 2, 1, 1, cache, -1, 1),
                        (16, 32, bk, 1, 2, 1, 0, cache, 8, 1),
                    ]
                )
        configs.extend(
            [
                (16, 32, 128, 1, 2, 1, 0, main, -1, 2),
                (16, 64, 128, 1, 4, 2, 0, main, -1, 2),
                (16, 64, 128, 1, 2, 2, 1, main, -1, 1),
                (16, 32, 256, 1, 2, 1, 0, main, 0, 1),
            ]
        )
    if 16 <= m <= 128:
        configs.extend(
            [
                (32, 64, 128, 2, 2, 8, 1, main, -1, 1),
                (32, 64, 128, 2, 2, 2, 0, main, -1, 2),
                (32, 32, 256, 2, 2, 2, 0, main, -1, 1),
                (32, 64, 256, 2, 2, 2, 1, main, -1, 1),
                (32, 32, 128, 1, 2, 1, 0, main, -1, 2),
                (32, 64, 128, 2, 2, 2, 0, lines[1], -1, 1),
            ]
        )
    if m >= 64:
        for cache in [main, lines[1]]:
            configs.extend(
                [
                    (64, 64, 128, 2, 2, 2, 0, cache, -1, 2),
                    (64, 64, 128, 2, 2, 2, 1, cache, -1, 1),
                    (64, 128, 64, 2, 4, 2, 0, cache, -1, 2),
                    (64, 128, 128, 2, 4, 2, 0, cache, -1, 1),
                    (64, 128, 64, 2, 2, 4, 0, cache, -1, 1),
                ]
            )
            if m >= 128:
                configs.extend(
                    [
                        (128, 128, 64, 4, 2, 8, 0, cache, -1, 2),
                        (128, 128, 64, 4, 2, 8, 0, cache, -1, 1),
                        (128, 64, 64, 4, 2, 8, 0, cache, -1, 2),
                        (128, 64, 128, 4, 2, 8, 0, cache, -1, 1),
                        (128, 128, 32, 4, 4, 4, 0, cache, -1, 2),
                    ]
                )
    for bm, bn, bk, wm, wn, gm, r, bc, pad, st in configs:
        yield dict(
            kernel="head_wmma",
            group_tile_m=bm,
            group_tile_n=bn,
            stage_k=bk,
            waves_m=wm,
            waves_n=wn,
            group_m=gm,
            rotate=r,
            right_cache_modifier=bc,
            pad=pad,
            stages=st,
            schedule=int(m >= 64),
        )


def make_plan(screened, extra=None):
    if extra is not None:
        regular = make_plan(screened)
        assert (
            extra
            and not extra.keys() & regular.keys()
            and extra.keys() <= screened.keys()
        )
        assert all(s["kernel"] == "head_wmma" for s in extra.values())
        return {k: dict(v, kernel="capped_wmma") for k, v in extra.items()}
    return {
        k: dict(v, kernel="capped_wmma")
        for k, v in screened.items()
        if v["kernel"] == "head_wmma" and int(k.split("/")[1]) >= 8
    }


def freeze(paths):
    routes = {}
    for path in paths:
        for line in path.read_text().splitlines():
            item = json.loads(line)
            assert item["stage"] == "screen"
            ref = item["options"][0]["us"]
            assert item["options"][0]["spec"] == "stock"
            key = item["key"]
            best = min(item["options"][1:], key=lambda e: e["us"])
            assert key not in routes, key
            routes[key] = best["spec"]
    return routes


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("screens", nargs="+", type=Path)
    a = p.parse_args()
    plan = freeze(a.screens)
    a.dest.write_text(json.dumps(plan, sort_keys=True, indent=2) + "\n")
    print(
        a.dest,
        len(plan),
        "frozen; no timings from the screen are used to promote a route",
    )
