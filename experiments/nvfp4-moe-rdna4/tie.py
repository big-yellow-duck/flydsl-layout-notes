"""Place tied FP32 accumulator operands at different points of the inner loop."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    shapes = dict.fromkeys(t[:5] for t in tiles[:5])
    for bm, bk, gm in (
        (32, 128, 16),
        (48, 128, 16),
        (64, 128, 16),
        (64, 64, 32),
        (64, 128, 32),
        (96, 128, 32),
        (128, 64, 32),
        (128, 64, 64),
        (192, 128, 48),
    ):
        shapes[bm, 64 if gate else 128, bk, gm, 16 if gate else 32] = None
    for bm, bn, bk, gm, gn in shapes:
        if bk < 64:
            continue
        prefix = 4100 | ((71 if gate else 68) << 47)
        if gm == 16:
            prefix |= (5 << 30) | (1 << 51)
        if not gate:
            prefix |= 256
        for pack in (0, 512):
            for place in range(1, 16):
                cfg = bm, bn, bk, gm, gn, prefix | pack, 1 | (place << 54)
                if valid(gate, n, k, cfg):
                    yield cfg
