"""Check short fused projections near the dot and WMMA crossover."""


def route(m, n, k):
    if n == 96 and k == 5120 and 11 <= m <= 40:
        return "rows8"
    if m == 2 and k == 7168 and 512 < n <= 2048 and n % 16 == 0:
        return "rows2"
    return "control"


def cases():
    yield 96, 5120, [*range(5, 43), 48, 64, 80]
    for n in (80, 112, 128):
        yield n, 5120, [10, 11, 16]
    for n in (
        496,
        512,
        528,
        544,
        560,
        576,
        592,
        608,
        640,
        672,
        704,
        736,
        768,
        832,
        896,
        960,
        1008,
        1024,
        1040,
        1088,
        1152,
        1280,
        1536,
        1792,
        1920,
        2016,
        2032,
        2048,
        2064,
        2112,
    ):
        yield n, 7168, [1, 2, 3, 4] if n in (512, 528, 576, 768, 2048, 2064) else [2]
    for n, k in [(576, 6144), (576, 8192), (2048, 8192), (5120, 2048)]:
        yield n, k, [2, 3]


def audit_cases():
    """Exercise every width that selects a two-row tile and each BA tail."""
    yield 96, 5120, list(range(11, 41))
    for n in range(528, 2049, 16):
        yield n, 7168, [2]
