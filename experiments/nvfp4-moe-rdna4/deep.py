"""Test 128-byte packed weight rows and a single 16-byte scale read per stage."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i, _, _ = shape
    n, k = (i, h) if gate else (h, i)
    if k % 256:
        # Supply the corresponding ordinary candidates for joint compositions.
        yield from (cfg for cfg in tiles[:8] if valid(gate, n, k, cfg))
        return
    for bm in (32, 48, 64, 80, 96, 128, 160, 192):
        for width in (64, 128):
            for gm in (16, 32, 48, 64):
                for gn in (16,) if gate else (16, 32):
                    bn = width // (2 if gate else 1)
                    if bm % gm or (bm // gm) * (bn // gn) < 4:
                        continue
                    for mode in (0, 2, 256, 2048, 1, 7):
                        if mode & 1 and width == 64:
                            continue
                        cfg = bm, bn, 256, gm, gn, (4612 | mode), 1
                        if valid(gate, n, k, cfg):
                            yield cfg
