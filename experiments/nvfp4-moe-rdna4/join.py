"""Tune the top-k read policy, row placement and use of scalar addresses."""

from common import SHAPES


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    if direct or down[0] == 0:
        return
    flags = down[5] if len(down) == 7 else 0
    if flags & (1 << 54):
        return
    h = SHAPES[model][0] // ((flags >> 21) & 63 or 1)
    for mode in range(1, 10):
        for group in (0, 1, 2, 3):
            nt = 32 << group
            for size in range(3):
                vec = 2 << size
                if h % (vec * 32):
                    continue
                if mode in (2, 3, 9) and h % (vec * nt):
                    continue
                # Keep a second group size for the vector route and uniform row tests.
                if (
                    group
                    and mode not in (2, 3, 9)
                    and (mode not in (1, 7, 8) or group > 1)
                ):
                    continue
                code = 9 + (mode - 1) * 12 + 3 * group + size
                yield gate, down, False, (post & ~255) | code
