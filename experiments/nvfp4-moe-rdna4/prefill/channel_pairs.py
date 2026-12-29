"""Form adjacent BF16 vectors by changing weight ownership before the WMMA."""

from itertools import product

from common import SHAPES
from panels import valid
from positions import control

SHIFT = 184


def validate():
    # The three possible locations for the permutation have identical
    # channel ownership at WMMA and identical checkpoint byte offsets.
    for cols, width, reps in product((64, 128, 256), (2, 4), (1, 2)):
        size = 16 * width

        def read(n, size=size, width=width):
            return (n // size) * size + (n % 16) * width + n % size // 16

        def write(n, size=size, width=width):
            return (n // size) * size + (n % width) * 16 + n % size // width

        indexes = range(cols * reps)
        assert [write(read(n)) for n in indexes] == list(indexes)
        for start in range(0, cols * reps, size):
            for lane in range(16):
                first = start + lane * width
                expected = list(range(first, first + width))
                assert [
                    read(start + slot * 16 + lane) for slot in range(width)
                ] == expected


def layouts(tile, gate, n, k):
    if len(tile) != 7:
        return
    bm, bn, bk, gm, gn, f, u = tile
    if (
        k % bk
        or bk not in (64, 128, 256)
        or f & (32 | (2047 << 36) | (1 << 54) | (1 << 61))
        or u
        & (
            (3 << 3)
            | (3 << 9)
            | (511 << 17)
            | (1 << 31)
            | (31 << 49)
            | (63 << 64)
            | (7 << 73)
            | (7 << 84)
            | (31 << 93)
            | (15 << 98)
            | (7 << 102)
            | (127 << 117)
        )
    ):
        return
    if f >> 55 & 3 == 3 and f >> 57 & 3 and u % 8 == 1:
        return
    flags = f & ~(3 << 57)
    mode = u & ~((1 << 27) | (3 << 124) | (15 << 58))
    for channels in (32, 64):
        if channels > bn or gate and channels == 64:
            continue
        blocks = [gm]
        if channels > gn and gm > 16:
            blocks.append(max(16, gm // 32 * 16))
        for rows in dict.fromkeys(blocks):
            if bm % rows or rows > gm:
                continue
            for method in range(1, 4):
                flags0 = flags if gm != rows else f
                for policy in range(4):
                    if policy == 0:
                        tag, cfg = mode, flags0
                    elif policy == 1:
                        tag, cfg = mode, flags0 ^ 256
                    elif policy == 2:
                        if not flags0 & 256:
                            continue
                        tag, cfg = mode ^ (4 << 44), flags0
                    else:
                        if not u & (3 << 7):
                            continue
                        tag, cfg = mode & ~((3 << 7) | (7 << 11)), flags0
                    proposal = (
                        bm,
                        bn,
                        bk,
                        rows,
                        channels,
                        cfg,
                        tag | ((method + (3 if channels == 64 else 0)) << SHIFT),
                    )
                    if valid(gate, n, k, proposal):
                        yield proposal


def options(table, model, m):
    base = table[model, m][1]
    g, d, direct, post = control(base) or base
    h, i = SHAPES[model][:2]
    if not direct:
        for a in layouts(g, True, i, h):
            yield a, d, False, post
        for b in layouts(d, False, h, i):
            yield g, b, False, post


if __name__ == "__main__":
    validate()
