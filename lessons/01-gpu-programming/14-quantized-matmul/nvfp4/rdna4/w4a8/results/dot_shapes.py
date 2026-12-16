"""BF16 dot grids at the weight and scale streaming boundaries."""

from catalog import PROJECTIONS


def route(m, n, k):
    if n < 2048 or n % 16 or k % 256 or not 2048 <= k <= 8192 or not 1 <= m <= 3:
        return "control"
    if m == 3 and (
        n > 6144
        or k not in (2048, 2560, 3584)
        or (k == 2048 and n >= 2560 and n % 64 == 0)
    ):
        return "control"
    if (m, n, k) == (2, 2048, 2048):
        return "control"
    if m == 2 and (k > 6144 or n * k > 35 * 1024**2):
        return "control"
    if 23 * 1024**2 <= n * k <= 35 * 1024**2:
        return "weights" if m == 1 else "split"
    return "both"


def cases():
    for n, k in sorted(PROJECTIONS):
        if n >= 2048 and k <= 16384:
            yield n, k, [1, 2]
    for n, k in (
        (1536, 4096),
        (2032, 4096),
        (2048, 4096),
        (2064, 4096),
        (2048, 6144),
        (2560, 2048),
        (2560, 7168),
        (3072, 3072),
        (3072, 5120),
        (3072, 8192),
        (3584, 7168),
        (4096, 4096),
        (4096, 6144),
        (4096, 6400),
        (4096, 8192),
        (4096, 8704),
        (5120, 4096),
        (5120, 5120),
        (6144, 5120),
        (6144, 6144),
        (7168, 3072),
        (8192, 4096),
        (8192, 5120),
        (8192, 8192),
        (10240, 3072),
    ):
        yield n, k, [1, 2]
    for n in (5872, 5888, 5904, 6128, 6160, 7680, 8944, 8960, 8976):
        yield n, 4096, [1, 2]
    for n, k in (
        (2048, 2048),
        (2192, 2048),
        (2544, 2048),
        (2640, 2048),
        (2560, 2560),
        (4096, 2560),
        (4096, 3584),
        (5120, 3584),
        (6144, 3584),
        (6160, 3584),
    ):
        yield n, k, [1, 2, 3]


def confirm_cases(n, k, sizes):
    """Recheck the changed model cases and the edges of the eight-column path."""
    return [
        m
        for m in sizes
        if route(m, n, k) != "control"
        and ((n, k) in PROJECTIONS or (m >= 2 and (k in (4096, 5120) or m == 3)))
    ]
