"""Perturb the full-layer winners after adding the more recent tiling options."""

import random

from common import RESULTS, SHAPES
from confirm import decisions
from extensions import BANDS, OUTPUT
from panels import valid
from waves import maps

REFERENCE = RESULTS / "twelfth.jsonl"


def nearby(tile, gate, rng):
    bm, bn, _, gm, gn, f, u = tile
    f &= ~(BANDS | OUTPUT)
    # Earlier full-layer screens picked the tile and epilogue together.
    # Hold them together while trying other wave placement and K schedules.
    for code in maps(bm // gm, bn // gn):
        yield f, u | (code << 58)
    for code in range(1, 16):
        yield f, u | (code << 54)
    for pos in (49, 50, 51, 53, 12, 8, 3):
        yield f ^ (1 << pos), u
    if gate:
        for mode in (0, 1, 2, 3):
            yield (f & ~(3 << 47)) | (mode << 47), u
    for binding in range(4):
        yield (f & ~(3 << 9)) | (binding << 9), u
    if not f & 64:
        for hints in (0, 1, 8, 16, 32, 40, 48, 64, 128, 320, 360, 365, 366, 438):
            yield (f & ~(511 << 27)) | (hints << 27), u
    for scheme in (0, 1, 2, 4, 5, 6):
        for mask in (0, 256):
            if not mask and scheme % 4 == 1:
                continue
            front = (f & ~256) | mask
            yield front, (u & ~(7 << 14)) | (scheme << 14)
            yield front ^ (1 << 51), (u & ~(7 << 14)) | (scheme << 14)
    for _ in range(36):
        # Draw cross terms independently. Keep the buffer allocation
        # and the K16 ordering fixed in this experiment.
        flags = f
        if not (f & 64):
            hint = rng.choice((0, 8, 40, 48, 64, 320, 360, 365, 438))
            flags = (f & ~(511 << 27)) | (hint << 27)
            flags = (flags & ~(3 << 55)) | (rng.randrange(4) << 55)
        flags ^= rng.choice((0, 0, 1 << 51, 1 << 50, 1 << 53, 1 << 49))
        flags ^= rng.choice((0, 256, 4096, 512, 1024))
        fetch = rng.choice((0, 1, 2, 5, 6))
        mode = (u & ~(7 << 14)) | (fetch << 14)
        if rng.randrange(2):
            mode |= rng.randrange(16) << 58
        if rng.randrange(2):
            mode |= rng.randrange(16) << 54
        yield flags, mode


def layouts(shape, gate, tiles):
    model = next(name for name, dims in SHAPES.items() if shape == dims)
    table = decisions(REFERENCE)
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    rng = random.Random(2181 + n + gate)
    tested = set()
    for m in (512, 256, 1024, 2048, 8192, 4096, 128):
        cfg = table[model, m][1][int(not gate)]
        if len(cfg) != 7 or cfg in tested:
            continue
        tested.add(cfg)
        for flags, u in nearby(cfg, gate, rng):
            if (u >> 14) % 4 == 1 and not flags & 256:
                continue
            if flags & (1 << 54) or flags & 32 or flags >> 59:
                continue
            if u & 24 and flags & 8:
                continue
            mapped = (*cfg[:5], flags, u)
            if valid(gate, n, k, mapped):
                yield mapped
