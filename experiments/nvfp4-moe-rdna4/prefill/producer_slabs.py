"""Write the next projection's K slices in the workgroup that finishes a row."""

import numpy as np
from common import SHAPES
from matched_pairs import complete
from slab import WIDTHS, layouts
from tune import incompatible

CHECK_WORKLISTS = True
MASK = 15 << 87


def offsets(row, column, rows, k, block, mode):
    """Byte addresses of vector memory transactions, without the base pointer."""
    span = WIDTHS[(mode - 1) % 5]
    bands = k // span
    index, offset = divmod(column * block, span)
    if mode <= 5:
        location = index * rows + row
    elif mode <= 10:
        mask = (bands & -bands) - 1
        location = (index ^ (row & mask)) * rows + row
    else:
        base = row // 16 * 16
        count = np.minimum(16, rows - base)
        location = base * bands + index * count + row % 16
    return location * span + offset


def validate():
    """Each 16-byte read fetches exactly two neighboring 8-byte writes."""
    count = 0
    for k in sorted({v for h, i, _, _ in SHAPES.values() for v in (h, i)}):
        for rows in (1, 15, 16, 31, 67):
            for mode in range(1, 16):
                if k % WIDTHS[(mode - 1) % 5]:
                    continue
                r, c = np.indices((rows, k // 8))
                for wide in (False, True):
                    dst = c // 8 * 8 + c % 2 * 4 + c % 8 // 2 if wide else c
                    writes = offsets(r, dst, rows, k, 8, mode)
                    reads = offsets(r, dst // 2, rows, k, 16, mode)
                    assert np.array_equal(writes, reads + dst % 2 * 8)
                    assert np.array_equal(
                        np.sort(writes.ravel()), np.arange(0, rows * k, 8)
                    )
                    count += writes.size
    return count


def unsliced(tile):
    return *tile[:6], tile[6] & ~MASK


def options(table, model, m):
    if m < 256:
        return
    shape = SHAPES[model]
    h, i, _, _ = shape
    for gate, down, direct, post in dict.fromkeys(table[model, m]):
        if direct or len(gate) != 7 or len(down) != 7:
            continue
        if not (complete(gate) or complete(down)):
            continue
        # The setup kernel owns the token row. Only a gate that finishes
        # its own descriptor can produce route rows in this experiment.
        a = unsliced(gate)
        b = unsliced(down) if complete(gate) else down
        left = list(layouts(a, h))
        right = list(layouts(b, i)) if complete(gate) else []
        for first, second in [
            (a, b),
            *((t, b) for t in left),
            *((a, t) for t in right),
            *zip(left, right, strict=False),
        ]:
            plan = first, second, False, post
            if not incompatible(shape, plan):
                yield plan
