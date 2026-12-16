"""Fused KV projection shapes near the 28-wave reduction."""


def route(m, n, k):
    if k == 7168 and 544 <= n <= 640 and n % 32 == 0 and 5 <= m <= 8:
        return "peak8"
    if k == 7168 and 320 <= n <= 1024 and n % 32 == 0 and 9 <= m <= 16:
        return "peak16"
    return "control"


def cases():
    for n in (288, 304, *range(320, 1025, 32), 1040, 1056, 1536, 2048):
        ms = list(range(1, 18)) if n == 576 else [8, 9, 12, 13, 16]
        if n in (320, 512, 544, 608, 640, 672, 768, 1024):
            ms = [2, 3, 4, 5, 6, 7, 8, *range(9, 17)]
        yield n, 7168, ms
    for n, k in [(576, 6144), (576, 8192), (2048, 8192), (5120, 2048), (6144, 4096)]:
        yield n, k, [4, 8, 9, 16]
