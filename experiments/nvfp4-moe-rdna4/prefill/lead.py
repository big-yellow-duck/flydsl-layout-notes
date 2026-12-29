"""Vary the prefetch distance of weights, inputs and K16 scales separately."""

from common import SHAPES
from panels import valid
from positions import control

SHIFT = 160


def choices(tile, gate, h, i):
    if len(tile) != 7:
        return
    n, k = (i, h) if gate else (h, i)
    bm, bn, bk, gm, gn, f, u = tile
    if k % bk or k < 4 * bk or bk not in (64, 128):
        return
    if (
        f & (32 | (2047 << 36) | (1 << 54))
        or u
        & (
            (3 << 3)
            | (3 << 9)
            | (511 << 17)
            | (1 << 31)
            | (63 << 64)
            | (7 << 84)
            | (15 << 98)
            | (7 << 102)
            | (7 << 109)
            | (127 << 117)
        )
        or u & (1 << 28)
        and (k // bk) % (u % 8)
    ):
        return
    if f >> 55 & 3 == 3 and f >> 57 & 3:
        return
    u &= ~(3 << 29)
    # Bit 0 selects checkpoint weights, bit 1 the routed activations and
    # bit 2 the checkpoint scales. A banked scale already covers all K.
    masks = (1, 2, 3) if u >> 62 & 1 else (1, 2, 3, 4, 5, 6, 7)
    for distance in (1, 2, 3):
        for mask in masks:
            for tweak in range(4 if mask in (1, 5) and distance != 3 else 1):
                flags = f
                mode = u
                if tweak == 1:
                    if (f >> 30) & 7 not in (0, 5):
                        continue
                    flags ^= 5 << 30
                elif tweak == 2:
                    if (f >> 33) & 7 not in (0, 5) or u >> 62 & 1:
                        continue
                    flags ^= 5 << 33
                elif tweak == 3:
                    # Let LLVM schedule the prefetch without group hints,
                    # or extend the loop if it is already unconstrained.
                    if u & (3 << 7):
                        mode &= ~((3 << 7) | (7 << 11))
                    elif not u & (1 << 28) and u % 8 == 1:
                        mode += 1
                    else:
                        continue
                plan = (
                    bm,
                    bn,
                    bk,
                    gm,
                    gn,
                    flags,
                    mode | (distance << 29) | (mask << SHIFT),
                )
                if valid(gate, n, k, plan):
                    yield plan


def options(table, model, m):
    base = table[model, m][1]
    g, d, direct, post = control(base) or base
    h, i = SHAPES[model][:2]
    if not direct:
        for a in choices(g, True, h, i):
            yield a, d, False, post
        for b in choices(d, False, h, i):
            yield g, b, False, post
