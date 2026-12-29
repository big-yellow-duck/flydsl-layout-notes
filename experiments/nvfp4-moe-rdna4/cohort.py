"""Split the K loop among cooperating wave groups that each stage both inputs."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    both = 2 if gate else 1
    for bm, gm in (
        (16, 16),
        (32, 16),
        (32, 32),
        (48, 16),
        (48, 48),
        (64, 16),
        (64, 32),
        (64, 64),
        (96, 32),
        (96, 48),
        (128, 32),
        (128, 64),
    ):
        for width in (32, 64, 128):
            bn = width // both
            for gn in (16, 32):
                if gm * gn * both > 2048 or gn * both > 64 or bn % gn:
                    continue
                waves = bm // gm * (bn // gn)
                for ways in (2, 4):
                    if not 2 <= waves <= 16 // ways:
                        continue
                    for bk in (32, 64, 128):
                        if k % (ways * bk):
                            continue
                        if bk == 32 and (k % (ways * 64) == 0 or (gn // 16 * both) % 2):
                            continue
                        if bk == 128 and (ways > 2 or waves < 4):
                            continue
                        if (bm + width) * bk * ways + 4 * bm * width * (
                            ways - 1
                        ) > 65536:
                            continue
                        flags = 4612 | (256 if not gate else 0) | (5 << 30) | (4 << 47)
                        for vec in [0, 2, 1] if bk == 64 else [2]:
                            for offset in (0, 1):
                                mode = ways - 1 + offset + 4 * vec
                                u = 1 | (mode << 98)
                                tile = bm, bn, bk, gm, gn, flags, u
                                if valid(gate, n, k, tile):
                                    yield tile
