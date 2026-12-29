"""Vary the starting K panel across workgroups to spread checkpoint accesses."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    pool = dict.fromkeys(t[:5] for t in tiles[:7])
    for bm, bk, gm in (
        (32, 128, 16),
        (48, 128, 16),
        (64, 128, 16),
        (64, 64, 32),
        (128, 64, 64),
        (96, 128, 48),
        (192, 128, 48),
        (128, 128, 32),
    ):
        pool[bm, 64 if gate else 128, bk, gm, 16 if gate else 32] = None
    for bm, bn, bk, gm, gn in pool:
        steps = k // bk
        rotations = set()
        for scheme in range(24):
            mapping = []
            stride = 1 << (scheme % 4)
            for index in range(steps):
                if scheme < 16:
                    rotation = index * stride % steps
                elif scheme < 20:
                    rotation = index % (2 * stride)
                else:
                    rotation = (index % (2 * stride)) * (steps // (2 * stride))
                mapping.append(rotation)
            key = scheme // 4 if scheme < 16 else 0, tuple(mapping)
            if not any(mapping) or key in rotations:
                continue
            rotations.add(key)
            flags = 4612 | ((71 if gate else 68) << 47)
            if not gate:
                flags |= 256
            if i % 128 == 0 or gate:
                flags |= 5 << 30
            cfg = bm, bn, bk, gm, gn, flags, 1 | ((scheme + 1) << 39)
            if valid(gate, n, k, cfg):
                yield cfg
