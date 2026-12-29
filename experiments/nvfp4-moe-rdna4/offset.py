"""Keep the common K displacement in a scalar buffer addressing operand."""

from common import SHAPES


def choices(tile, k):
    """Restrict byte addresses to whole, aligned panels in ordinary row order."""
    if len(tile) != 7:
        return
    _, _, bk, _, _, flags, u = tile
    if k % bk or bk not in (64, 128, 256) or flags & (2 | 32 | 64 | (1 << 61)):
        return
    if u & (
        (3 << 9)
        | (511 << 17)
        | (1 << 31)
        | (1 << 62)
        | (63 << 64)
        | (7 << 84)
        | (15 << 87)
        | (15 << 98)
    ):
        return
    for policy in (7, 15, 4, 12, 2, 10, 6, 14, 1, 3, 11, 5, 13):
        yield *tile[:6], u | (policy << 105)


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    if direct:
        return
    h, i = SHAPES[model][:2]
    left = list(choices(gate, h))
    right = list(choices(down, i))
    for g in left:
        yield g, down, False, post
    for d in right:
        yield gate, d, False, post
    for g, d in zip(left, right):
        yield g, d, False, post
    for g, d in zip(left[:4], reversed(right[:4])):
        yield g, d, False, post


def probes(model):
    """Exercise the activation, weight and scale offsets separately and together."""
    h, i = SHAPES[model][:2]
    for j, code in enumerate((1, 2, 4, 7, 10, 12, 15)):
        for fast in (False, True):
            base = 4612 | (5 << 30) | ((1 << 49) if fast else 0)
            policy = code << 105
            cache = 2 | (1 << 28) if fast else 1
            depth = 64 if fast or j % 2 else 128
            windows = 4 if fast else 1
            columns = 128 if (h // windows) % 128 == 0 else 64
            gate = 64, 64, depth, 16, 16, base, policy | cache
            down_bk = 64 if i % depth else depth
            if fast and i % (2 * down_bk):
                cache = 1
            if fast:
                base |= (1 << 17) | (windows << 21)
            down = 64, columns, down_bk, 32, 32, base, policy | cache
            yield "uniform byte offsets", gate, down
    if i % 256 == 0:
        gate = 64, 64, 128, 16, 16, 4612, 1 | (15 << 105)
        down = 32, 128, 256, 16, 32, 4612, 1 | (15 << 105)
        yield "wide scale vector", gate, down
