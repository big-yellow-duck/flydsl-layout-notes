"""Try moving the LDS barrier before the last K16 partials."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i, _, _ = shape
    n, k = (i, h) if gate else (h, i)
    for bm, bn, bk, gm, gn, f, u in tiles[:7]:
        if f & (1 | 2 | 16 | 32) or f >> 55 or bk < 64:
            continue
        for lag in range(1, 4):
            for place in range(4):
                if lag == 3 and place < 2:
                    continue
                for fence in (0, 1, 2, 3) if place == 2 else (0,):
                    choice = u + (lag << 3) + (place << 5) + (fence << 7)
                    cfg = bm, bn, bk, gm, gn, f, choice
                    if valid(gate, n, k, cfg):
                        yield cfg
