"""Fused QKV catalog entries and nearby output widths."""

models = {(6144, 4096), (8192, 3840), (28672, 4096)}


def selected(n, k):
    if k == 3840:
        return n >= 6144
    return n >= 4352 and (n <= 5120 or n >= 8192 or (-n) % 1024 <= 256)


def examples():
    for k in (3840, 4096):
        for n in (
            4352,
            4384,
            4608,
            4864,
            5088,
            5120,
            5888,
            5920,
            6112,
            6144,
            6176,
            6400,
            6656,
            6912,
            7136,
            7168,
            7680,
            7936,
            7968,
            8160,
            8192,
            8224,
            9216,
            10240,
            12288,
            16384,
            24576,
            28672,
            32768,
        ):
            if selected(n, k):
                yield n, k


def audited():
    for k in (3840, 4096):
        widths = set(range(4128 if k == 4096 else 6144, 8193, 32))
        widths.update(n for n, depth in examples() if depth == k)
        for n in range(9216, 32769, 1024):
            widths.update((n - 32, n, n + 32))
        widths.update((34816, 49152, 51200, 65536))
        for n in sorted(widths):
            if selected(n, k):
                yield n, k


def controls():
    # Previously slower widths and all excluded 32-column steps alongside the cutoffs.
    for k in (3840, 4096):
        for n in range(3840, 8193, 32):
            if not selected(n, k):
                yield n, k
