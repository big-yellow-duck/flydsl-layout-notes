"""Ask the backend to interleave matrix, scale and LDS work in different groups."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    pool = dict.fromkeys(t[:5] for t in tiles[:5])
    for bm, bk, gm in (
        (48, 128, 16),
        (64, 128, 16),
        (64, 64, 32),
        (96, 64, 32),
        (128, 64, 32),
        (128, 64, 64),
        (128, 128, 64),
        (192, 128, 48),
    ):
        pool[bm, 64 if gate else 128, bk, gm, 16 if gate else 32] = None
    for bm, bn, bk, gm, gn in pool:
        calls = (gm // 16) * (gn // 16) * (2 if gate else 1) * (bk // 16)
        if bk < 64:
            continue
        for idx in range(24):
            width = 1 << (idx % 4)
            if calls // width < 2 or calls // width > 32:
                continue
            flags = (4612 | (71 << 47)) if gate else (4868 | (68 << 47))
            if gm == 16:
                flags |= 5 << 30
            for mode in (0, 2):
                # The active issue code uses two fields normally consumed
                # by the mutually exclusive lag and private-weight paths.
                u = 1 | ((idx // 8 + 1) << 7) | ((idx % 8) << 11) | (mode << 14)
                cfg = bm, bn, bk, gm, gn, flags, u
                if valid(gate, n, k, cfg):
                    yield cfg
