"""Complete 32-block grids with 12–18 MiB of weights on the short WMMA path."""

from catalog import PROJECTIONS


def route(m, n, k):
    if (
        k not in (3840, 4096, 5120, 6144)
        or n % 1024
        or not 24 * 1024**2 <= n * k < 36 * 1024**2
    ):
        return "control"
    if 3 <= m <= 8:
        return "read8"
    return "read16" if 9 <= m <= 16 else "control"


def cases():
    for k in (3840, 4096, 5120, 6144):
        ns = [n for n in range(4096, 10240, 1024) if route(4, n, k) != "control"]
        for n in ns:
            yield n, k, list(range(1, 18) if (n, k) in PROJECTIONS else range(3, 17))
        for n in (ns[0] - 1024, ns[0] + 32, ns[-1] - 32, ns[-1] + 1024):
            yield n, k, [8, 16]
    for n, k in [
        (2048, 8192),
        (5120, 2048),
        (8192, 3072),
        (12288, 3072),
        (16384, 4096),
        (16384, 5120),
    ]:
        yield n, k, [4, 8, 9, 16]
