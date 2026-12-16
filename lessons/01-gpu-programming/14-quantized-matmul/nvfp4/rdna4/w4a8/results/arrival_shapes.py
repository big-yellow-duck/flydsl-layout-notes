"""Shapes for validating single-column and panel dot reads and global split-K."""

SPLITS = (
    (2048, 8192),
    (5120, 2048),
    (5120, 6144),
    (4096, 14336),
    (5120, 14336),
    (5120, 17408),
    (5120, 32768),
)


def splits():
    for n, ks in (
        (1088, [8192]),
        (1536, [8192, 14336]),
        (1984, [8192]),
        (2048, [7168, 8192, 16384]),
        (2112, [6144, 8192]),
        (2560, [6144, 8192, 14336]),
        (3072, [6144, 8192, 14336]),
        (3584, [8192, 14336]),
        (4032, [12288, 16384]),
        (4096, [6144, 8192, 13312, 14336, 17408, 32768]),
        (4160, [13312, 17408]),
        (4480, [8192, 14336]),
        (4608, [2048, 8192, 17408]),
        (4800, [2048, 13312]),
        (5056, [2048, 14336, 17408]),
        (
            5120,
            [2048, 6144, 8192, 12288, 13312, 14336, 16384, 17408, 18432, 28672, 32768],
        ),
    ):
        for k in ks:
            sizes = list(range(33, 49)) if (n, k) in SPLITS else [33, 40, 48]
            yield n, k, 0, sizes


def prefetch_dot(m: int, n: int, k: int, columns: int) -> bool:
    """Read the dot tile's weight groups together on small, full-wave grids."""
    if k % 512:
        return False
    if columns == 1:
        return k <= (4096 if m > 2 else 6144)
    # The K64 panels keep 32 weight words live per lane. Limit the
    # grid to 20,480 threads to keep the benefit of reading ahead.
    return columns == 16 and n <= 160 and k <= 6144 and m * n * k <= 5 * 1024**2


def dots(full=False):
    for columns, limit, depth in [(1, 96, 6144), (16, 160, 6144)]:
        for n in range(16, limit + 1, 16):
            for k in range(2048, depth + 1, 512):
                if columns == 1:
                    ms = list(range(1, 96 // n + 1))
                else:
                    # The 96-column BA projection uses WMMA from M=11.
                    last = 10 if (n, k) == (96, 5120) else 16
                    ms = list(range(768 // n + 1, last + 1))
                ms = [m for m in ms if prefetch_dot(m, n, k, columns)]
                if not ms:
                    continue
                if full:
                    yield n, k, columns, ms
                    continue
                yield n, k, columns, sorted({ms[0], ms[-1]})
