"""Time the BF16 read and FP8 write of the quantizer between the two projections."""

from extensions import BANDS


def encode(tile, read, write):
    # Zero leaves the corresponding global copy alone. Higher codes select
    # a buffer copy with cache modifier equal to the code minus one.
    assert 0 <= read <= 7 and 0 <= write <= 8
    choice = read * 9 + write
    return *tile[:6], (tile[6] & ~(127 << 117)) | choice << 117


def options(table, model, m):
    g, d, direct, post = table[model, m][1]
    if direct or len(d) != 7:
        return
    if len(g) == 7 and (g[5] & (BANDS | 32) or g[6] & (1 << 31)):
        return
    if d[6] & ((1 << 64) | (15 << 87)):
        return
    if not 1 <= (post >> 8 & 31) <= 16:
        # Use one workgroup per row to make the two memory operations explicit.
        post = (post & ~(31 << 8)) | (8 << 8)
        yield g, d, False, post
    for read in range(8):
        for write in (0, 1, 2, 3, 4, 8):
            yield g, encode(d, read, write), False, post
    for read in (0, 1, 6):
        for write in (5, 6, 7):
            yield g, encode(d, read, write), False, post


def probes(model):
    gate = 48, 64, 128, 16, 16, 4612 | 256, 1 | (3 << 44)
    for style in (0, 1, 2, 3):
        # Ordinary, wide, metadata, then wide with metadata.
        f = 4612 | (1 << 17) | 256
        if style & 1:
            f |= 2048 | (3 << 59)
        if style & 2:
            f |= 1 << 62
        down = 48, 128, 64, 16, 32, f, 1
        for read, write in ((0, 8), (1, 0), (1, 1), (6, 4), (3, 6), (7, 8)):
            yield "route cache", gate, encode(down, read, write)
