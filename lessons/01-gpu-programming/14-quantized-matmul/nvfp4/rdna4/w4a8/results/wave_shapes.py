"""Shapes for testing the final barrier and eight-row WMMA mapping."""


def tile(config, n, k):
    return (
        (
            config.group_tile_m,
            config.stage_k,
            config.waves_per_group_m,
            config.waves_per_group_n,
            config.split_k,
        )
        == (64, 128, 1, 4, 1)
        and n <= 12288
        and k >= 4096
    )


def skip_barrier(n, k):
    return 5120 < n <= 12288 and k >= 4096 and k % 512 == 0


def spread_rows(n, k):
    return k != 7168 or n <= 640


def cases():
    for n in (1536, 2048):
        for k in (4096, 4352, 4608, 4864):
            for m in (97, 128):
                yield m, n, k
    for n, ks in (
        (5184, (4096, 4352, 5120, 8192)),
        (5632, (4096, 4608, 6144, 8192)),
        (6144, (4096, 4352, 4608, 4864, 5120, 6144, 7168, 8192, 14336)),
        (7168, (8192,)),
        (7232, (4096, 5120, 6144)),
        (7680, (4096, 4352, 4608, 5120, 8192)),
        (8128, (4096, 5120, 8192)),
        (8256, (4096, 4608, 5120, 7168)),
        (9216, (4096, 5120, 6144, 8192)),
        (10240, (4096, 5120, 6144, 8192, 12288)),
        (12288, (4096, 5120, 6144, 8192, 16384)),
    ):
        for k in ks:
            for m in range(49, 65) if (n, k) == (6144, 4096) else (49, 56, 64):
                yield m, n, k


def covered():
    for n in range(544, 769, 32):
        yield n, 7168
    for n in range(1024, 2049, 32):
        yield n, 8192
    for n in (*range(1024, 3073, 64), *range(3840, 5121, 64)):
        yield n, 2048


def neighbors():
    for n, k in covered():
        if n in (
            544,
            576,
            640,
            672,
            704,
            736,
            768,
            1024,
            1056,
            1088,
            1280,
            1536,
            1792,
            1984,
            2016,
            2048,
            2112,
            2560,
            3072,
            3840,
            4096,
            4608,
            5056,
            5120,
        ):
            yield n, k


def primary(n, k):
    return (n, k) in ((2048, 8192), (576, 7168), (5120, 2048))
