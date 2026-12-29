"""Move one, two or all input streams ahead at the prefill transition."""

from itertools import product

from bias import encode
from common import SHAPES
from panels import valid
from positions import control
from threshold import BANK, CACHE, CASES, PHASE, previous

LEAD = 168
ROTATE = 152


def codes(tile):
    _, _, _, _, _, f, u = tile
    # Keep only the existing configuration's stream layout and policy.
    assert not u & (
        (3 << 9) | (511 << 17) | (1 << 31) | (63 << 64) | (7 << 84) | (3 << 91)
    )
    assert not f & (32 | (2047 << 36) | (1 << 54))
    for method in (0, 2, 5, 6, 7):
        yield encode(tile, method)


def proposals(base, gate, n, k):
    bm, bn, bk, gm, _gn, f, u = base
    assert bk == 128 and k % bk == 0 and gm == 16
    active = u & ~(3 << 29)
    if active & CACHE:
        assert (k // bk) % (active % 8) == 0
    # Wide loads in the scale bank already cover K in advance.
    masks = (1, 2, 3) if active & BANK else (1, 2, 3, 4, 5, 6, 7)
    for start in codes((*base[:6], active)):
        code = start[-1] >> 70 & 7
        for distance, mask in product((1, 2, 3), masks):
            tag = start[-1] | distance << 29 | mask << LEAD
            # Keep the producer count divisible by the K packets used
            # per wave. The last packet is still loaded exactly once.
            tile = (*start[:6], tag)
            if not valid(gate, n, k, tile):
                continue
            yield tile
            if distance != 1 or code == 0:
                continue
            if gate:
                if mask in (1, 3, 5):
                    for height in (48, 64):
                        if height != bm:
                            yield height, *tile[1:]
                if active & BANK:
                    if mask == 1:
                        for mode in (1, 4, 11, 15):
                            yield *tile[:6], tag | mode << ROTATE
                elif mask in (1, 5) and not active & CACHE:
                    for phase in (0, 4, 16, 32 + 256 + 17):
                        phase_bits = (phase & 31) << 39 | (phase >> 5) << 112
                        yield *tile[:6], (tag & ~PHASE) | phase_bits
            else:
                if mask == 4 and code in (2, 5, 6):
                    for packets in (1, 2, 4, 5, 8, 10):
                        if n % (bn * packets):
                            continue
                        flags = (f & ~(63 << 21)) | (
                            packets if packets > 1 else 0
                        ) << 21
                        yield *tile[:5], flags, tag
                if mask in (1, 2, 4) and code in (2, 5):
                    yield *tile[:6], tag ^ (1 << 27)
            if mask in (1, 4, 5) and not active & BANK:
                yield *tile[:5], f ^ (5 << 33), tag
            if mask in (1, 2, 4, 5) and code in (2, 5, 6):
                yield *tile[:5], f ^ (5 << 30), tag


def options(table, model, m):
    if (model, m) not in CASES:
        return
    h, i = SHAPES[model][:2]
    current = table[model, m][1]
    for base in (current, previous(model, m)):
        g, d, direct, post = control(base) or base
        assert not direct
        yield g, d, False, post
        for a in proposals(g, True, i, h):
            yield a, d, False, post
        for b in proposals(d, False, h, i):
            yield g, b, False, post
