"""Stage K8 chunks in separate planes of LDS and vary the row pitch."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    pool = dict.fromkeys(t[:5] for t in tiles[:9])
    for bm, bk, gm in (
        (48, 128, 16),
        (64, 128, 16),
        (64, 64, 32),
        (128, 64, 64),
        (96, 128, 48),
        (192, 128, 48),
        (128, 128, 32),
    ):
        pool[bm, 64 if gate else 128, bk, gm, 16 if gate else 32] = None
    # A separate plane for every group of eight elements gives a contiguous
    # 16-row LDS read. Gaps shift the producer lanes across successive planes.
    for bm, bn, bk, gm, gn in pool:
        for a, b in (
            (1, 1),
            (2, 2),
            (3, 3),
            (4, 4),
            (5, 5),
            (6, 6),
            (7, 7),
            (2, 4),
            (4, 2),
            (6, 4),
            (4, 6),
            (1, 0),
            (0, 1),
            (2, 0),
            (0, 2),
            (4, 0),
            (0, 4),
        ):
            pad = (0, 0, 1, 2, 4, 6, 8, 12)
            if (bm + pad[a] + bn * (2 if gate else 1) + pad[b]) * bk > 65536:
                continue
            flags = 4612 | ((71 if gate else 68) << 47)
            if not gate or gm <= 16:
                flags |= 256
            cfg = bm, bn, bk, gm, gn, flags, 1 | (a << 33) | (b << 36)
            if valid(gate, n, k, cfg):
                yield cfg
