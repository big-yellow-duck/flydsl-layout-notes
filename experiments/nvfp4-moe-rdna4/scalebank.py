"""Compare contiguous fetches of every K16 scale with streaming per-stage scales."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    pool = dict.fromkeys(t[:5] for t in tiles[:8])
    for bm, bk, gm in (
        (32, 64, 16),
        (32, 128, 16),
        (48, 128, 16),
        (64, 128, 16),
        (64, 64, 32),
        (64, 128, 32),
        (96, 128, 48),
        (128, 64, 32),
        (128, 64, 64),
        (128, 128, 64),
        (192, 128, 48),
    ):
        pool[bm, 64 if gate else 128, bk, gm, 16 if gate else 32] = None
    for bm, bn, bk, gm, gn in pool:
        width = bn * (2 if gate else 1)
        if bk < 64 or k % bk:
            continue
        steps = k // bk
        groups = bk // 16
        for code in range(8):
            span = (1, 2, 4, 1)[code % 4]
            if steps % span or groups * span > 16:
                continue
            capacity = width * (k // 16)
            if code % 4 == 3:
                capacity += groups * (steps if code < 4 else width)
            if capacity + (bm + width) * bk > 65536:
                continue
            for hints in (0, 40, 360):
                flags = 4612 | (hints << 27) | ((71 if gate else 68) << 47)
                if not gate:
                    flags |= 256
                for fetch in (0, 2):
                    u = (1 << 62) | (code << 11) | (fetch << 14) | 1
                    cfg = bm, bn, bk, gm, gn, flags, u
                    if valid(gate, n, k, cfg):
                        yield cfg
