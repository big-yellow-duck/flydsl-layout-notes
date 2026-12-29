"""Choose the K panel start from both the column tile and the routed row tile."""

from common import RESULTS, SHAPES
from confirm import decisions
from panels import valid


def patterns(steps):
    # Neighboring workgroups can share the same activation and scales but
    # address different checkpoint columns. Test them at different K phases.
    pairs = [
        (1, 2),
        (1, 4),
        (1, 8),
        (2, 1),
        (2, 4),
        (2, 8),
        (4, 1),
        (4, 2),
        (4, 8),
        (8, 1),
        (8, 2),
        (8, 4),
        (3, 0),
        (5, 0),
        (7, 0),
        (11, 0),
        (13, 0),
        (15, 0),
        (0, 3),
        (0, 5),
        (0, 7),
        (0, 11),
        (1, 3),
        (3, 1),
        (3, 5),
        (5, 3),
        (7, 1),
        (5, 5),
        (9, 8),
        (9, 4),
        (10, 4),
        (12, 8),
        (12, 4),
        (14, 2),
        (15, 1),
    ]
    biased = [(a, b) for a, b in pairs[:12] if a == 8 or b == 8]
    biased += [(0, 1), (0, 4), (0, 8), (1, 1), (4, 4)]
    xor = [
        (1, 1),
        (2, 1),
        (4, 1),
        (8, 1),
        (8, 2),
        (8, 4),
        (8, 8),
        (4, 8),
        (2, 8),
        (2, 4),
        (4, 2),
        (4, 4),
        (3, 5),
        (5, 3),
    ]
    seen = set()
    for kind, variants in enumerate((pairs, biased, xor)):
        span = 1 << (steps.bit_length() - 1) if kind == 2 else steps
        for a, b in variants:
            dx, dy = a % span, b % span
            if not (dx or dy) or (kind, dx, dy) in seen:
                continue
            seen.add((kind, dx, dy))
            yield 32 + kind * 256 + 16 * dy + dx


def encode(code):
    return ((code & 31) << 39) | ((code >> 5) << 112)


def shapes(shape, gate):
    bn, gn = (64, 16) if gate else (128, 32)
    model = next(m for m, s in SHAPES.items() if s == shape)
    table = decisions(RESULTS / "pitched.jsonl")
    for m in (256, 512, 1024, 2048, 8192):
        tile = table[model, m][1][not gate]
        if len(tile) == 7:
            yield tile[:5]
    for bm, bk, gm in (
        (48, 128, 16),
        (64, 128, 16),
        (64, 64, 16),
        (128, 128, 32),
        (128, 64, 64),
        (64, 64, 32),
    ):
        yield bm, bn, bk, gm, gn
    if not gate:
        yield 32, 64, 256, 16, 16
        yield 32, 128, 256, 16, 32


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    f = 4612 | (71 if gate else 68) << 47
    if not gate:
        f |= 256
    if i % 128 == 0 or gate:
        f |= 5 << 30
    for dims in dict.fromkeys(shapes(shape, gate)):
        bk = dims[2]
        steps = k // bk
        if bk < 64 or steps < 2 or (gate and k % bk):
            continue
        for code in patterns(steps):
            cfg = *dims, f, 1 | encode(code)
            if valid(gate, n, k + (-k % bk), cfg):
                yield cfg


def probes(model):
    i = SHAPES[model][1]
    for a, b, c in (
        (1, 2, 0),
        (8, 1, 0),
        (3, 5, 0),
        (4, 1, 1),
        (15, 7, 1),
        (8, 8, 2),
        (5, 3, 2),
    ):
        mode = encode(32 + c * 256 + b * 16 + a)
        gate = 64, 64, 128, 16, 16, 4612, 1 | mode
        for bk in (64, 128, 256):
            f = 4612 | (1 << 17) | (5 << 30)
            if bk == 64:
                f |= 2 << 21
            tail = 6 << 109 if i % bk and bk == 256 else 0
            down = 48, 128, bk, 16, 32, f, 1 | mode | tail
            yield "joint K rotation", gate, down
