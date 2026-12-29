"""Combine fast scale loads and paired down stores with the measured tile shapes."""

import random

from common import RESULTS, SHAPES
from confirm import decisions
from panels import valid

CACHE, PAIR = 1 << 28, 1 << 27
IN_ORDER = (1023 << 17) | (2047 << 36)


def templates(shape, gate):
    origin = decisions(RESULTS / "nineteenth.jsonl")
    model = next(key for key, value in SHAPES.items() if value == shape)
    h, i, _, _ = shape
    k = h if gate else i
    seen = set()
    for m in (512, 256, 1024, 2048, 8192, 4096):
        tile = origin[model, m][1][not gate]
        if len(tile) != 7:
            continue
        dims = tile[:5]
        if dims in seen:
            continue
        seen.add(dims)
        yield dims, tile[5] & ~IN_ORDER
    for bm, gm, bk in (
        (48, 16, 128),
        (64, 16, 128),
        (64, 32, 64),
        (96, 32, 128),
        (128, 32, 128),
        (128, 64, 64),
        (192, 48, 128),
    ):
        dims = (
            bm,
            64 if gate else 128,
            bk if k % bk == 0 else 64,
            gm,
            16 if gate else 32,
        )
        if dims not in seen:
            yield dims, 4612 | (5 << 30)
            seen.add(dims)


def schedules(dims, flags, k, gate, rng):
    _, _, bk, gm, gn = dims
    if bk not in (64, 128):
        return
    # Keep K16 in order. A scale vector must fit in one 128-bit load.
    flags &= ~((3 << 59) | 64 | 16 | 8 | 2)
    flags |= 4096
    buffered = (2 | CACHE) if k % (bk * 2) == 0 else 1
    paired = PAIR if not gate and not gn % 32 else 0
    variants = [buffered | paired]
    if paired and buffered != 1:
        variants.extend([buffered, paired | 1])
    if bk == 64 and k % 256 == 0:
        variants.append(4 | CACHE | paired)
    for plan in variants:
        yield flags, plan
        for bit in (49, 50, 51, 53, 8):
            yield flags ^ (1 << bit), plan
        for fetch in (1, 2, 5, 6):
            yield (flags | 256) if fetch & 3 == 1 else flags, plan | (fetch << 14)
        for policy in (0, 1, 5):
            yield (flags & ~(7 << 30)) | (policy << 30), plan
    # Try independent choices for register placement, skipped slots, cache
    # hints and when the row metadata becomes live. A fixed draw makes the
    # candidate stream reproducible across reruns of the projection screen.
    for _ in range(34):
        plan = rng.choice(variants)
        hints = rng.choice((0, 1, 8, 9, 40, 41, 48, 320, 360, 365, 438))
        epilogue = rng.choice((0, 4, 12, 16, 20, 24, 28, 68, 76, 84, 92))
        if gate:
            epilogue |= rng.choice((0, 3, 35))
        fetch = rng.choice((0, 0, 1, 2, 5, 6))
        f = flags & ~((511 << 27) | (15 << 55) | (127 << 47) | (7 << 8))
        f |= (hints << 27) | (epilogue << 47)
        f |= rng.choice((0, 1, 1, 2)) << 9
        if fetch & 3 == 1 or rng.randrange(2):
            f |= 256
        f |= rng.choice((0, 0, 1, 2, 3)) << 55
        if gm > 16:
            f |= rng.choice((0, 0, 1, 3)) << 57
        yield f, plan | (fetch << 14)


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    rng = random.Random(5759 + k + int(gate))
    for dims, flags in templates(shape, gate):
        for f, u in schedules(dims, flags, k, gate, rng):
            tile = *dims, f, u
            if valid(gate, n, k, tile):
                yield tile
