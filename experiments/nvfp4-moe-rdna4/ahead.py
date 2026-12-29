"""Issue the next two or three global reads while reusing one pair of LDS panels."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    for bm, bn, bk, gm, gn, f, u in tiles[:12]:
        if u > 4 or f & (16 | 32) or k < 4 * bk:
            continue
        for distance in (1, 2, 3):
            for mode in (0, 4, 12, 20):
                for mask in (0, 256):
                    flags = f & ~(256 | (31 << 47))
                    flags |= (mode << 47) | mask
                    tile = bm, bn, bk, gm, gn, flags, 1 | (distance << 29)
                    if valid(gate, n, k, tile):
                        yield tile
