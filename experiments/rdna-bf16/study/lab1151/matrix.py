"""Freeze the gfx1151 grid, including head layouts and compact sink GEMMs."""

from collections import Counter
from common import SHAPES, RUNS, shape, json
from configs import candidates
from plans import dump, rows
from rank import priority, mm
import sys

small = (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128)
large = (256, 512, 1024, 1856, 2048, 4096, 6336, 8192)


def grid():
    for sid, item in enumerate(SHAPES):
        n, k = shape(sid)
        stride = k + 64 if not k % 1024 else k
        for m in (*small, *large):
            yield sid, m, n, k, stride
            if stride != k and (sid in mm or (m <= 128 and item["kind"] == "head")):
                yield sid, m, n, k, k


def key(m, n, k, s):
    return f"gfx1151/{m}/{n}/{k}/{s}"


def plans():
    already = {r["route"] for r in rows(["p0"])}
    plans = {"dense": {}, "heads": {}, "long": {}, "longhead": {}, "compact": {}}
    for sid, m, n, k, s in grid():
        route = key(m, n, k, s)
        if route in already:
            continue
        compact = s == k and k % 1024 == 0
        head = SHAPES[sid]["kind"] == "head"
        if m in large and sid in priority and not head and not compact:
            continue
        if m in large:
            tag = "longhead" if head else "long"
        else:
            tag = "heads" if head else "dense"
        if compact and not head:
            tag = "compact"
        pool = candidates(m, n, k, "refined")
        if m in (16, 32, 64) and n % 32 == 0 and k % 256 == 0:
            pool.extend(
                [
                    dict(
                        kernel="local_k",
                        group_tile_m=32,
                        group_tile_n=32,
                        stage_k=256,
                        waves_k=8,
                        right_cache_modifier=0,
                    )
                ]
            )
        if m <= 32 and k % 128 == 0:
            pool.extend(
                [
                    dict(
                        kernel="stream",
                        group_tile_n=64,
                        stage_k=128,
                        waves_n=2,
                        pad=-1,
                        rotate=1,
                        direct=1,
                        right_cache_modifier=h,
                    )
                    for h in (3, 6)
                ]
            )
        if m >= 512 and n % 128 == 0 and k >= 1024 and k % 128 == 0:
            pool.append(
                dict(
                    kernel="prefetch",
                    group_tile_m=128,
                    group_tile_n=128,
                    stage_k=64,
                    waves_m=4,
                    waves_n=2,
                    pad=-1,
                    group_m=32,
                    schedule=1,
                    stages=2,
                )
            )
        assert pool, route
        plans[tag][route] = pool
    for tag, plan in plans.items():
        dump(tag + "_grid", plan)
    print("all", sum(1 for _ in grid()))


def check(tags):
    measured = {r["route"] for r in rows(tags)}
    missing = [
        (sid, key(m, n, k, s))
        for sid, m, n, k, s in grid()
        if key(m, n, k, s) not in measured
    ]
    print("measured", len(measured), "missing", len(missing), missing[:6])
    return missing


if __name__ == "__main__":
    if len(sys.argv) == 1:
        plans()
    else:
        check(sys.argv[1:])
