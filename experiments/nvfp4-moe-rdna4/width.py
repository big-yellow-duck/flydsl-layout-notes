"""Reduce repeated activation reads by sharing wider output panels."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    count = 0
    for width in (256, 512):
        bn = width // (2 if gate else 1)
        if n % bn:
            continue
        for bm in (32, 48, 64, 80, 96, 128, 160, 192, 256):
            for gm in (16, 32, 48, 64):
                for channels in (32, 64, 16):
                    if gate and channels < 32:
                        continue
                    gn = channels // (2 if gate else 1)
                    waves = (bm // gm) * (width // channels)
                    if waves < 8 or waves > 16 or bm % gm:
                        continue
                    for bk in (64, 128):
                        for variant in (0, 1, 2, 3, 4, 5):
                            mask = 256 if not gate or variant == 1 else 0
                            flags = mask | 4612 | (4 << 47)
                            if variant == 1:
                                flags |= (64 | 3 * gate) << 47
                            elif variant == 2:
                                flags |= 2
                            elif variant == 3:
                                flags |= 2048
                            elif variant == 4:
                                flags |= 1 << 55
                            elif variant == 5:
                                flags |= 5 << 30
                            tile = bm, bn, bk, gm, gn, flags, 1
                            if valid(gate, n, k, tile):
                                yield tile
                                count += 1
    if not count:
        yield from tiles[:6]
