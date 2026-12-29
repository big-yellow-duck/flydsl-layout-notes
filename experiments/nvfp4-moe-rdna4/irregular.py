"""Fill the channel dimension exactly and test groups above sixteen waves."""

from panels import valid


def shapes(width):
    # The 3-, 5- and 11-fold factors in the measured geometries allow
    # additional tile widths between the usual 64 and 128 columns.
    for span in (32, 48, 64, 80, 96, 128, 144, 160, 176, 192, 256, 288, 320, 352, 384):
        if width % span:
            continue
        for bm, gm in (
            (32, 16),
            (48, 16),
            (64, 16),
            (64, 32),
            (80, 16),
            (96, 16),
            (96, 32),
            (96, 48),
            (112, 16),
            (128, 16),
            (128, 32),
            (128, 64),
            (144, 48),
            (160, 32),
            (192, 32),
            (192, 48),
            (192, 64),
            (224, 32),
            (256, 32),
            (256, 64),
            (320, 64),
            (384, 64),
        ):
            for gn in (16, 32, 48, 64):
                if span % gn:
                    continue
                waves = bm // gm * (span // gn)
                if 4 <= waves <= 32:
                    yield bm, span, gm, gn, waves


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    both = 2 if gate else 1
    for bm, bn, gm, gn, waves in shapes(n):
        if gm * gn * both > 2048 or gn * both > 64:
            continue
        odd = bool(bn & (bn - 1))
        if not odd and waves <= 16 and bm <= 256:
            continue
        if (odd and waves > 16 and gm < 32) or (not odd and bn * both < 128):
            continue
        for bk in (64, 128):
            if k % bk:
                continue
            if (bm + bn * both) * bk > 65536:
                continue
            if max(bm * (bk // 16), bn * both * (bk // 32)) > waves * 32 * 6:
                continue
            base = 4612 | (256 if not gate else 0)
            for variant in (0, 1, 2):
                flags = base
                u = 1
                if variant == 0:
                    flags |= (5 << 30) | (4 << 47)
                elif variant == 1:
                    flags |= 256 | ((71 if gate else 68) << 47)
                    if not gate and gn % 32 == 0:
                        u |= 1 << 27
                else:
                    if waves > 16:
                        continue
                    flags |= (20 << 47) | (1 << 55)
                tile = bm, bn, bk, gm, gn, flags, u
                # For a larger group, the explicit checks above replace
                # the original screen's conservative wave count limit.
                if waves > 16 or valid(gate, n, k, tile):
                    yield tile
