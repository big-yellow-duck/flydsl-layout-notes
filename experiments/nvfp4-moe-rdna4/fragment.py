"""Adjust the order and live ranges of FP8 WMMA fragments inside one K16 group."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    pool = dict.fromkeys(t[:5] for t in tiles[:6] if t[3] >= 32)
    for bm, bk, gm in (
        (64, 128, 32),
        (64, 64, 32),
        (64, 64, 64),
        (96, 64, 48),
        (96, 128, 48),
        (128, 64, 32),
        (128, 64, 64),
        (128, 128, 32),
        (128, 128, 64),
        (192, 64, 48),
        (192, 128, 48),
    ):
        pool[bm, 64 if gate else 128, bk, gm, 16 if gate else 32] = None
    for bm, bn, bk, gm, gn in pool:
        if bk < 64 or gm < 32:
            continue
        for code in range(1, 32):
            rows = 16 if code % 2 else 32
            if gm % rows or gm == rows:
                continue
            columns = (2 if gate else 1) * (gn // 16)
            if columns == 1 and (code - 1) // 2 % 4:
                continue
            if 17 <= code <= 24 and gm // rows * columns <= 4:
                continue
            f = 4612 | ((71 if gate else 68) << 47)
            if not gate:
                f |= 256
            cfg = bm, bn, bk, gm, gn, f, 1 | code << 49
            if valid(gate, n, k, cfg):
                yield cfg
