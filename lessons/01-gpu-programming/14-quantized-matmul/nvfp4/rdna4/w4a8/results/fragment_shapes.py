"""Boundary checks for scaling the eight outputs of each WMMA fragment."""


def route(m, n, k):
    if 17 <= m <= 32 and 4608 <= n <= 12288 and n % 64 == 0 and k == 2048:
        return "scale"
    if (
        49 <= m <= 64
        and 14848 <= n <= 16896
        and n % 64 == 0
        and 3072 <= k <= 8192
        and (
            k % 1024 == 0
            or (k <= 7168 and k % 512 == 0)
            or (k <= 4352 and k % 256 == 0)
        )
    ):
        return "fragment"
    return "control"


def cases():
    for n in (
        4032,
        4096,
        4352,
        4608,
        4864,
        5120,
        5376,
        5632,
        6144,
        7168,
        8192,
        10240,
        12288,
        12352,
        14336,
    ):
        yield n, 2048, list(range(16, 34)) if n == 5120 else [17, 24, 28, 32]
    for k in (2304, 3072, 4096):
        yield 4096, k, [17, 32]
    for n in (14848, 15360, 16000, 16384, 16896):
        for k in (3072, 3840, 4096, 5120, 6144, 7168, 8192):
            if n == 16384 and k in (3072, 5120):
                yield n, k, list(range(48, 66))
            else:
                yield n, k, [49, 56, 64]
    for n in (14784, 16960, 24576, 28672):
        for k in (3072, 5120):
            yield n, k, [49, 64]
    for k in (2816, 3328, 4352, 4864, 5632, 6656, 7680, 8448):
        yield 16384, k, [49, 64]
