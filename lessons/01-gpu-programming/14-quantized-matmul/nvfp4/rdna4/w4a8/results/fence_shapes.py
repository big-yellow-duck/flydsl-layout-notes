"""Shape grid for compiler scheduling of the K16 decode and scale loop."""

from catalog import PROJECTIONS


def route(m, n, k):
    if n % 64 or k % 256 or not 17 <= m <= 64 or not 2048 <= k <= 32768:
        return "control"
    # The separate BF16 converter needs full waves and at most 544 threads.
    widths = (8, 16) if k <= 7168 else (32, 64)
    if not any(k % (32 * width) == 0 and k <= 544 * width for width in widths):
        return "control"
    short = 5120 <= n <= 8192 and 3840 <= k <= 8192
    if m <= 32:
        return "short" if short and (n > 5120 or k < 8192) else "control"
    if (4096 < n <= 5120 and k < 6144 and (n < 4608 or k != 2048)) or (
        6144 < n <= 7168 and k <= 16384 and k != 8192
    ):
        return "local"
    if short and m <= 48 and n > 5120:
        return "short"
    if m >= 49:
        if n == 8192 and k > 3072 and (k % 2048 != 0 or (k >= 14336 and k % 8192 != 0)):
            return "square"
        if n != 8192 and 5120 < n <= 12288 and 4096 <= k <= 8192 and k % 1024 == 0:
            return "column"
    return "control"


def cases():
    for n, k in PROJECTIONS:
        if n >= 2048:
            yield (
                n,
                k,
                (
                    [17, 24, 31, 32, 33, 40, 48, 49, 52, 56, 60, 63, 64, 65]
                    if any(route(m, n, k) != "control" for m in (32, 48, 64))
                    else [64]
                ),
            )
    for n, depths in (
        (4160, (2048, 3072, 5120)),
        (4608, (2048, 3072, 4096, 5120, 5632, 6144)),
        (5120, (3072, 3840, 5120, 5632)),
        (5184, (4096, 6144, 8192)),
        (5632, (4096, 5120, 6144, 8192, 14336)),
        (6144, (3840, 4608, 5120, 7168, 8192, 17408)),
        (6208, (3072, 4096, 6144, 8192, 14336)),
        (6656, (3072, 4096, 5120, 7168, 16384)),
        (7168, (2048, 3072, 4096, 6144, 8192, 14336)),
        (7232, (4096, 6144, 8192)),
        (8128, (4096, 5120, 8192)),
        (
            8192,
            (
                3072,
                3328,
                3584,
                4096,
                4608,
                5120,
                6144,
                7168,
                8192,
                9216,
                10240,
                11264,
                12288,
                14336,
                16384,
                17408,
                20480,
                24576,
                32768,
            ),
        ),
        (8256, (4096, 5120, 8192)),
        (9216, (4096, 6144, 8192)),
        (10240, (4096, 5632, 7168, 8192)),
        (12288, (4096, 5120, 8192)),
        (12352, (4096, 5120)),
    ):
        for k in depths:
            rows = [49, 64]
            if route(48, n, k) != "control":
                rows[:0] = [33, 48]
            if route(32, n, k) != "control":
                rows[:0] = [17, 32]
            yield n, k, rows
