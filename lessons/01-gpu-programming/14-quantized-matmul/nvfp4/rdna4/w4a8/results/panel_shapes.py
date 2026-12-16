"""Full projections and grids around the five-fragment WMMA selector."""

from catalog import PROJECTIONS


def cases():
    for n, k in PROJECTIONS:
        if n >= 2048:
            yield n, k, [64, 65, 68, 72, 76, 79, 80, 81]
    for n, k in [
        (1984, 8192),
        (2048, 2304),
        (2048, 4096),
        (2048, 7168),
        (2048, 32768),
        (2112, 4096),
        (2112, 8192),
        (3072, 3072),
        (3584, 6144),
        (4096, 4096),
        (4096, 8192),
        (5056, 17408),
        (5120, 5120),
        (5184, 6144),
        (6144, 5120),
        (6144, 7168),
        (7168, 4096),
        (8192, 2048),
        (8192, 5120),
        (8192, 8192),
        (8192, 9216),
        (8256, 5120),
        (12288, 4096),
        (16384, 8192),
        (24576, 5120),
    ]:
        yield n, k, [65, 72, 80]


def audit_cases():
    tested = set()
    for n, k, ms in cases():
        tested.add((n, k))
        yield n, k, ms
    for n in (2048, 2112, 5120, 6144, 8192, 8256, 16384):
        for k in (2048, 2560, 3840, 4352, 5120, 6144, 7168, 8192, 12288, 16384, 32768):
            if (n, k) not in tested:
                yield n, k, [65, 80]
