"""Move writes to the alternate LDS tile ahead of the current scaled WMMA."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    for bm, gm in (
        (32, 16),
        (48, 16),
        (64, 16),
        (64, 32),
        (96, 32),
        (128, 32),
        (128, 64),
        (192, 48),
    ):
        for bk in (64, 128):
            bn = 64 if gate else 128
            gn = 16 if gate else 32
            if n % bn or k % bk:
                continue
            if bk == 128 and bm >= 96:
                continue
            for variant in range(5):
                cache = variant in (1, 3)
                if cache and k % (bk * 2):
                    continue
                distance = 1 if variant in (2, 3) else 0
                if variant == 4:
                    f = 4612 | (71 if gate else 68) << 47
                else:
                    f = 4612 | (5 << 30) | (4 << 47)
                if not gate:
                    f |= 256
                f |= 16
                for slot in (1, 2, 3, 5, 6, 7):
                    u = 2 | (int(cache) << 28) | (distance << 29) | (slot << 102)
                    if not gate and variant == 4:
                        u |= 1 << 27
                    tile = bm, bn, bk, gm, gn, f, u
                    if valid(gate, n, k, tile):
                        yield tile
