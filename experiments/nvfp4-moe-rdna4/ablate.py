"""Recheck optional work on the combined winners one feature at a time."""

from common import SHAPES
from extensions import BANDS, OUTPUT
from panels import valid
from rank import canonical
from selection import effective, schedule
from tune import incompatible


def remove_bits(value, masks):
    for mask in masks:
        if value & mask:
            yield value & ~mask


def projections(tile, gate, shape):
    if len(tile) == 7:
        f, u = tile[5:]
        # The secondary row kernel and full activation caches have their
        # own launchers. Remove the entire option before changing the body.
        for field in (511 << 17, 63 << 64):
            if u & field:
                plain = *tile[:6], u & ~field
                h, i = shape[:2]
                n, k = (i, h) if gate else (h, i)
                if valid(gate, n, k, plain):
                    yield plain
                return
        for bits in remove_bits(
            u,
            (
                3 << 14,
                1 << 16,
                1 << 27,
                1 << 28,
                3 << 29,
                31 << 39,
                7 << 44,
                3 << 47,
                31 << 49,
                15 << 54,
                15 << 58,
                1 << 63,
                7 << 70,
                7 << 73,
                7 << 76,
                31 << 79,
                7 << 84,
            ),
        ):
            yield *tile[:6], bits
        if not (u & ((3 << 7) | (3 << 9) | (1 << 62))):
            for bits in remove_bits(u, (7 << 11,)):
                yield *tile[:6], bits
        for bits in remove_bits(
            f,
            (
                511 << 27,
                127 << 47,
                3 << 55,
                3 << 57,
                1 << 62,
            ),
        ):
            # The cross-half metadata path needs masked stores. Late route
            # fetches can use a local shuffle with either store strategy.
            if (u >> 14 & 3) != 1 or bits & 256:
                yield *tile[:5], bits, u
        if not gate and f & OUTPUT and not u & (3 << 47) and not (f >> 54) & 1:
            yield *tile[:5], f & ~OUTPUT, u
    elif len(tile) == 4:
        rows, key, lanes, mode = tile
        if rows >= 16 and key >= 100:
            for bits in remove_bits(
                key - 100,
                (
                    3 << 16,
                    1 << 18,
                    3 << 19,
                    31 << 21,
                    7 << 26,
                    7 << 29,
                    31 << 32,
                ),
            ):
                yield rows, bits + 100, lanes, mode
        elif (rows == 1 and mode < 0) or (rows == 0 and mode > 0):
            for bits in remove_bits(
                abs(mode) - 1,
                (
                    63 << 10,
                    1 << 18,
                    1 << 19,
                    1 << 20,
                    127 << 21,
                    1 << 24,
                    3 << 25,
                    1 << 27,
                    7 << 28,
                    7 << 31,
                ),
            ):
                yield rows, key, lanes, (-1 if mode < 0 else 1) * (bits + 1)


def candidates(plan, shape):
    gate, down, direct, post = plan
    for g in projections(gate, True, shape):
        yield g, down, direct, post
    for d in projections(down, False, shape):
        yield gate, d, direct, post
    if len(gate) == 7 and gate[5] & BANDS:
        g = *gate[:5], gate[5] & ~BANDS, gate[6] & ~(3 << 47)
        d = (*down[:5], down[5] & ~BANDS, down[6]) if len(down) == 7 else down
        yield g, d, direct, post
    group = post >> 18
    tail = post & ((1 << 18) - 1)
    if group > 32:
        yield gate, down, direct, (((group - 1) % 32 + 1) << 18) | tail
    if group:
        yield gate, down, direct, tail
    for value in remove_bits(post, (31 << 13, 31 << 8, 255)):
        yield gate, down, direct, value


def supported(shape, plan):
    if incompatible(shape, plan):
        return False
    gate, down, _, post = plan
    before, after = post >> 13 & 31, post >> 8 & 31
    if before > 16 and post >> 18 and (post >> 18) - 1 & 8:
        return False
    if after > 16:
        if len(gate) == 7 and gate[5] & BANDS:
            return False
        if len(down) == 7 and down[5] >> 62:
            return False
    return True


def unique(model, m, choices):
    shape = SHAPES[model]
    h, i, e, top = shape
    seen = set()
    for p in choices:
        plan = canonical(p)
        if not supported(shape, plan):
            continue
        key = effective((m, h, e, i, top), schedule(plan, shape))
        if key not in seen:
            seen.add(key)
            yield plan


def options(table, model, m):
    for plan in dict.fromkeys(table[model, m]):
        yield from unique(model, m, (plan, *candidates(plan, SHAPES[model])))
