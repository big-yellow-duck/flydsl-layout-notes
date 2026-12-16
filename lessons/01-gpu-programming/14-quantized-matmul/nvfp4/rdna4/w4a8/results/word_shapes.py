"""BF16 projections at the boundaries for packed K16 scale reads from LDS."""

from catalog import PROJECTIONS


def route(m, n, k):
    if not 33 <= m <= 64 or n % 64 or not 2048 <= k <= 32768 or k % 256:
        return "control"
    if not any(
        k % (32 * w) == 0 and k // w <= 544
        for w in ((16, 8) if k <= 7168 else (32, 64))
    ):
        return "control"
    if 6144 < n <= 7168 and 3072 <= k <= 16384 and k != 8192:
        return "local"
    if n >= 24576 and 3072 <= k <= 8192:
        return "wide"
    if m >= 49:
        if 2048 < n <= 5120 and k >= 6144:
            return "split"
        if n == 8192 and k > 3072:
            return "square" if k % 2048 or (k >= 14336 and k % 8192) else "control"
        if 5120 < n <= 12288 and 3072 <= k <= 8192:
            return "middle"
    return "control"


def cases():
    tests = {p: {49, 64} for p in PROJECTIONS if route(64, *p) != "control"}
    for n, depths in (
        (2048, (8192,)),
        (2112, (6144,)),
        (2880, (7168,)),
        (3072, (8192,)),
        (4608, (12288,)),
        (5120, (5120,)),
        (5184, (4096,)),
        (5632, (3072, 8192, 14336)),
        (6144, (3840, 9216)),
        (6208, (3072,)),
        (6528, (4096,)),
        (6656, (7168,)),
        (7168, (8192, 16384)),
        (7232, (4096,)),
        (7680, (3584,)),
        (8192, (3072, 3584, 4096, 5120, 6144, 8192, 14336, 16384, 32768)),
        (9216, (5120,)),
        (12288, (4096, 8192)),
        (12352, (4096,)),
        (14336, (5120,)),
        (16384, (3072, 5120)),
        (24512, (4096,)),
        (24576, (3072, 8192)),
        (30720, (4096,)),
        (32768, (4096,)),
        (51200, (4096,)),
    ):
        for k in depths:
            tests[n, k] = {49, 64}
    for nk, ms in sorted(tests.items()):
        if route(33, *nk) != "control":
            ms.update((33, 48))
        if nk in (
            (4096, 14336),
            (5120, 6144),
            (6144, 4096),
            (8192, 3840),
            (7168, 5120),
            (28672, 4096),
        ):
            ms.update((32, 48, 65))
        yield *nk, sorted(ms)


def confirm_cases(n, k, sizes):
    """Repeat the model projections and a sample of each path at larger rotations."""
    return [m for m in sizes if route(m, n, k) != "control" and m == 64]


if __name__ == "__main__":
    from itertools import product

    from vllm.model_executor.kernels.linear.nvfp4.rdna4 import config, wmma

    rows = (16, 32, 33, 48, 49, 64, 65, 80, 96, 128, 256, 512)
    widths = (
        576,
        1024,
        2016,
        2048,
        2112,
        3072,
        4096,
        4608,
        5120,
        5152,
        5184,
        6144,
        6208,
        7168,
        7232,
        8192,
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
            assert wmma._packed_lds_scales(tile, n, k, fence) == (
                bf16 and route(m, n, k) != "control"
            ), (m, n, k, bf16)
