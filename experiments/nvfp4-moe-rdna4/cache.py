"""Fetch the block scales of multiple consecutive K slices in one vector."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    any_tile = False
    for bm, bn, bk, gm, gn, flags, _ in tiles[:10]:
        if bk not in (64, 128) or flags & (2 | 16 | 64):
            continue
        for span in (2, 4):
            if k % (bk * span) or bk * span > 256:
                continue
            for mode in (0, 4, 12, 20):
                for policy in (0, 5):
                    f = flags & ~((7 << 33) | (31 << 47))
                    f |= (mode << 47) | (policy << 33) | 4096
                    tile = (bm, bn, bk, gm, gn, f, span | (1 << 28))
                    if valid(gate, n, k, tile):
                        yield tile
                        any_tile = True
    if not any_tile:
        yield from tiles[:6]
