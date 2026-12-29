"""Transpose partials in LDS so each receiving wave can reduce a vector."""

from warp import leaders
from wavepairs import compose


def layouts(shape, gate, tiles):
    for bm, key, _, split in leaders(shape, gate):
        flags, mode = divmod(key - 100, 4)
        if split not in (2, 4, 8):
            continue
        cols = 2 if gate or flags & 16 else 1
        for adaptive in (0, 128) if bm > 16 else (0,):
            # All possible fragment counts have to support the vector.
            per_wave = (8 if adaptive else bm // 2) * cols // split
            for exchange, width in ((1, 2), (2, 4), (3, 1)):
                if per_wave % width:
                    continue
                # The new layout lets every participating wave write results.
                layout = (flags & ~128) | 4 | adaptive | (exchange << 17)
                for mask in (0, 2, 512, 1 << 16):
                    policy = layout ^ mask
                    yield bm, 100 + mode + policy * 4, False, split


def options(table, model, m):
    yield from compose(table, model, m, "exchange")
