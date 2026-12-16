"""Coverage of the 16-row fused WMMA kernel and neighboring selector paths."""


def route(m, n, k):
    if k == 2048 and n % 64 == 0 and 2048 <= n <= 6144 and 3 <= m <= 16:
        if (m == 3 and n < 2560) or (5 <= m <= 8 and (n <= 3072 or 3840 <= n <= 5120)):
            return "control"
        return "fused64"
    if (
        9 <= m <= 16
        and n % 32 == 0
        and (
            (k == 4096 and 3840 <= n <= 8192)
            or (k == 6144 and 4096 <= n <= 5120 and (-n) % 1024 <= 128)
        )
    ):
        return "fused32"
    return "control"


def cases():
    for n in (
        1984,
        2048,
        2496,
        2560,
        3072,
        3136,
        3584,
        3776,
        3840,
        4096,
        4608,
        4864,
        5120,
        5184,
        5632,
        6144,
        6208,
    ):
        yield n, 2048, list(range(3, 17)) if n == 5120 else [3, 4, 5, 8, 9, 12, 13, 16]
    for n in (
        2560,
        3808,
        3840,
        3872,
        4064,
        4096,
        4128,
        4320,
        4352,
        4608,
        4864,
        5120,
        5376,
        5632,
        5888,
        6144,
        6176,
        6400,
        6656,
        7040,
        7168,
        7680,
        8064,
        8160,
        8192,
        8224,
        9216,
    ):
        yield n, 4096, list(range(9, 17)) if n == 6144 else [9, 12, 13, 16]
    for n in (
        1024,
        1920,
        2016,
        2048,
        2944,
        3072,
        3968,
        4096,
        4960,
        4992,
        5024,
        5056,
        5088,
        5120,
        6016,
        6144,
        7168,
    ):
        yield n, 6144, list(range(9, 17)) if n == 5120 else [9, 12, 13, 16]
