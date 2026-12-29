"""Reuse one split-K activation fragment across four or eight output fragments."""

from wavepairs import compose


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    for bm, split in (
        (16, 1),
        (16, 2),
        (16, 4),
        (16, 8),
        (32, 1),
        (32, 2),
        (32, 4),
        (48, 2),
        (64, 2),
    ):
        for sets in range(1, 9):
            if not gate and sets % 2 == 0:
                continue
            cols = 4 if sets <= 4 else 8
            width = cols * (8 if gate else 16)
            if (
                n % width
                or bm * cols > 256
                or (split > 1 and bm * cols * split * 64 > 65536)
            ):
                continue
            if k // 64 < split or (cols == 8 and bm > 16):
                continue
            for mode, policy in (
                (2, 6958),
                (2, 6190),
                (1, 6958),
                (3, 6958),
                (2, 6990),
                (2, 6959),
            ):
                if sets > 4 and mode != 2:
                    continue
                flags = policy | (sets << 35)
                if split == 1:
                    flags &= ~(4 | 64 | 512)
                yield bm, 100 + mode + 4 * flags, False, split


def options(table, model, m):
    yield from compose(table, model, m, "channels")
