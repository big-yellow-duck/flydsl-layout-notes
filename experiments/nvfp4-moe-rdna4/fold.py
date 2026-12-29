"""Fold the router coefficient into the FP32 down-row scale during conversion."""

from extensions import BANDS


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    if direct or len(down) != 7:
        return
    if len(gate) == 7 and (gate[5] & (BANDS | 32) or gate[6] & (1 << 31)):
        return
    flags, u = down[5:]
    if flags & (BANDS | (1 << 54)) or u & ((511 << 17) | (63 << 64)):
        return
    flags |= 1 << 62
    # The paired metadata read subsumes broadcasting from lane 0.
    u &= ~((3 << 14) | (15 << 87) | (7 << 76))
    styles = ((post >> 8) & 31, 1, 3, 8, 10)
    for mode in (1, 2, 3):
        for gather in (0, 1 << 51):
            f = (flags & ~(1 << 51)) | gather
            for style in dict.fromkeys(styles):
                if not 1 <= style <= 16:
                    continue
                opts = u | (mode << 91)
                yield (
                    gate,
                    (*down[:5], f, opts),
                    False,
                    (post & ~(31 << 8)) | (style << 8),
                )
