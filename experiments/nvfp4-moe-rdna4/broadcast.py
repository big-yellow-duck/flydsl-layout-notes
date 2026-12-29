"""Share route metadata across 16 adjacent channels in the output wave."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i, _, _ = shape
    n, k = (i, h) if gate else (h, i)
    for bm, bn, bk, gm, gn, f, u in tiles[:9]:
        for strategy in (1, 2, 4, 5, 6):
            for early in (0, 1) if strategy != 4 else (0,):
                for mask in (0, 256):
                    # A cross-half broadcast requires active producers
                    # even on a wave with fewer than sixteen rows.
                    if not mask and strategy in (1, 5):
                        continue
                    flags = (f & ~(256 | (1 << 51))) | mask | (early << 51)
                    cfg = bm, bn, bk, gm, gn, flags, u + (strategy << 14)
                    if valid(gate, n, k, cfg):
                        yield cfg
