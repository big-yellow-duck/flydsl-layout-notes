"""Vary masked stores, row broadcasts and rounding on the wave epilogue."""

from warp import leaders
from wavepairs import compose


def layouts(shape, gate, tiles):
    for bm, key, _, split in leaders(shape, gate):
        flags, mode = divmod(key - 100, 4)
        # Dynamic calls keep the BF16 and FP8 boundaries fixed. Check all
        # activation arithmetic again in the complete layer.
        for rounding in (0, 2, 4, 6, 8, 10, 12, 14) if gate else (0, 8):
            for control in (0, 1, 16, 17):
                if not rounding and not control:
                    continue
                if control & 16 and split == 8 and bm == 16 and flags & 4:
                    continue
                if rounding not in (0, 14) and control == 16:
                    continue
                policy = flags | (rounding | control) << 19
                yield bm, 100 + mode + policy * 4, False, split


def options(table, model, m):
    yield from compose(table, model, m, "writes")
