from catalog import PROJECTIONS


def route(m, n, k):
    if n % 64 or k % 256 or (k > 4352 and k % 512) or (n, k) == (17408, 5120):
        return "control"
    if 97 <= m <= 128 and 4096 < n < 8192 and k == 2048:
        return "short"
    if 97 <= m <= 128 and n > 8192 and 3072 <= k <= 5120:
        return "wide"
    if (
        6144 <= n <= 8192
        and 3840 <= k <= 4352
        and ((1024 <= m <= 1280) or (97 <= m <= 128 and (n == 8192 or k >= 4096)))
    ):
        return "square"
    return "control"


def cases():
    tests = {(n, k): {97, 128} for n, k in PROJECTIONS if route(128, n, k) != "control"}
    for n, depths in [
        (4096, (2048,)),
        (4160, (2048,)),
        (4608, (2048,)),
        (5632, (2048,)),
        (6144, (2048, 4352)),
        (7168, (2048, 4096)),
        (8128, (2048,)),
        (8192, (2048, 4096, 4352, 5120)),
        (8256, (3072,)),
        (9216, (4096, 5120)),
        (12288, (3840,)),
        (14336, (3072,)),
        (16384, (5632,)),
        (24576, (4096,)),
        (32768, (5120,)),
        (34816, (4096,)),
        (5120, (17408,)),
        (2048, (8192,)),
    ]:
        for k in depths:
            tests[n, k] = {97, 128}
    for (n, k), ms in sorted(tests.items()):
        if route(1024, n, k) != "control":
            ms.update((1024, 1152, 1280))
        if (n, k) in [
            (6144, 4096),
            (8192, 3840),
            (16384, 5120),
            (5120, 2048),
            (34816, 5120),
        ]:
            ms.update((96, 111, 127, 129))
        yield n, k, sorted(ms)


if __name__ == "__main__":
    from itertools import product

    import word_shapes
    from vllm.model_executor.kernels.linear.nvfp4.rdna4 import config, wmma

    rows = (
        16,
        32,
        33,
        48,
        49,
        64,
        65,
        80,
        96,
        97,
        128,
        129,
        256,
        512,
        1023,
        1024,
        1280,
        1281,
        2048,
    )
    widths = (
        576,
        1024,
        2016,
        2048,
        2112,
        3072,
        4096,
        4160,
        4608,
        5120,
        5152,
        5184,
        6144,
        6208,
        7168,
        7232,
        8128,
        8192,
        8256,
        9216,
        12288,
        14336,
        16384,
        17408,
        22528,
        24576,
        28672,
        51200,
    )
    for m, n, k in product(rows, widths, range(2048, 33280, 256)):
        for bf16 in (True, False):
            converted = bf16 and config.select_activation(m, n, k) is not None
            tile = config.select_schedule(m, n, k, bf16_conversion=converted)
            fence = wmma._fence_wmma(tile, n, k)
            expected = bf16 and (
                word_shapes.route(m, n, k) != "control" or route(m, n, k) != "control"
            )
            assert wmma._packed_lds_scales(tile, n, k, fence) == expected, (
                m,
                n,
                k,
                bf16,
            )
