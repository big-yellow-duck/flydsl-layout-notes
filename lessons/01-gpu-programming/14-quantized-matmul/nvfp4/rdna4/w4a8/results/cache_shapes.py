"""Shape list for testing RDNA 4 weight and scale reads."""

from catalog import PROJECTIONS, TOKENS


def cases():
    for n, k in PROJECTIONS:
        ms = set(TOKENS)
        if n >= 2048:
            ms.update((17, 33, 48, 49, 56, 65, 96, 97))
            if n <= 8192 and k <= 8192:
                ms.update((1023, 1025, 1152, 1280, 1281))
        yield n, k, sorted(ms)


def fused_hint(m, n, k, activation):
    width, columns = activation
    if width <= 16:
        return None
    if k == 7168 and columns == 32 and n <= 1024:
        return 5
    if k == 8192 and n >= 1024 and columns == 16 and 2 <= m <= 4:
        return 1
    if k == 2048 and columns == 32 and 5 <= m <= 8:
        return 1
    return None
