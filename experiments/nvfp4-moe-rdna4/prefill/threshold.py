"""Cross K scheduling, scale placement and exact FP8 codes at two transitions."""

from functools import cache
from itertools import product

from bias import encode
from common import RESULTS, SHAPES
from phase import encode as rotate
from positions import control
from records import materialize
from tune import restore, rows

CASES = {
    ("Qwen4", 1024): "corners-qwen4-final",
    ("Qwen3.8", 2048): "corners-qwen38-final",
}
PHASE = rotate(1023)
BANK = 1 << 62
CACHE = 1 << 28


@cache
def previous_winners():
    selected = {}
    with materialize(RESULTS) as (paths, _):
        for key, name in CASES.items():
            data = rows(paths[name])
            next(data)
            (case,) = data
            assert (case["model"], case["m"]) == key
            selected[key] = restore(case["selector"])
    return selected


def previous(model, m):
    return previous_winners()[model, m]


def gates(seed, h):
    # Contiguous 16-byte loads supply 32 checkpoint values. A wave owns
    # both projections of the same 16 rows and 16 intermediate channels.
    bm, bn, bk, gm, gn, f, u = seed
    assert (bn, bk, gm, gn) == (64, 128, 16, 16)
    assert not u & ((511 << 17) | (1 << 31))
    flags = f & ~(7 << 33)
    base = u & ~((7 << 11) | BANK | CACHE | PHASE | 7)
    phases = (0, 4, 16, 21, 32 + 256 + 17 * 8, 32 + 256 + 17 * 4)
    for rows_per_tile, phase in product((48, 64), phases):
        modes = [(1, 0), (1, 5)]
        if phase in (0, 4, 16) and h % 256 == 0:
            modes.append((2 | CACHE, 5))
        # Rotate the resident scale bank in step with the two input operands.
        if phase in (0, 21, 32 + 256 + 17 * 8) and (h // bk) % 2 == 0:
            for permutation in (0, 1, 4, 11):
                modes.append((1 | BANK | (1 << 11) | (permutation << 152), 5))
        for mode, hint in modes:
            tag = base | rotate(phase) | mode
            tile = rows_per_tile, bn, bk, gm, gn, flags | hint << 33, tag
            for code in (0, 2, 5):
                yield encode(tile, code)
        if rows_per_tile == bm:
            # Test the fast schedule on the original width with varying
            # activation cache hints and no extra output address arithmetic.
            for read, code in product((0, 1, 2, 5), (2, 5)):
                policy = (f & ~(7 << 27)) | (read << 27)
                tag = base | rotate(phase) | 1
                yield encode((bm, bn, bk, gm, gn, policy, tag), code)


def downs(seed, h, i):
    bm, bn, bk, gm, gn, f, u = seed
    assert (bm, bn, bk, gm, gn) == (48, 128, 128, 16, 32)
    assert not u & ((511 << 17) | BANK | CACHE | PHASE)
    width = h // bn
    counts = (0, 2, 4, 5, 10) if width == 20 else (0, 2, 4, 8)
    for windows in counts:
        flags = (f & ~(63 << 21)) | (windows << 21)
        for packed, code in product((0, 1), (0, 2, 5)):
            bits = (u & ~(1 << 27)) | (packed << 27)
            tile = bm, bn, bk, gm, gn, flags, bits
            yield encode(tile, code)
            for hint in (0, 5):
                alt = (flags & ~(7 << 27)) | (hint << 27)
                yield encode((bm, bn, bk, gm, gn, alt, bits), code)
            if i // bk >= 4 and code in (2, 5):
                for phase in (1, 32 + 256 + 17):
                    yield encode(
                        (bm, bn, bk, gm, gn, flags, bits | rotate(phase)), code
                    )
        # A fourth group of waves can absorb tails beyond 48 in one tile.
        for code in (0, 2, 5):
            yield encode((64, bn, bk, gm, gn, flags, u), code)


def options(table, model, m):
    if (model, m) not in CASES:
        return
    base = table[model, m][1]
    original = control(base) or base
    anchor = previous(model, m)
    h, i = SHAPES[model][:2]
    assert not original[2] and not anchor[2]
    yield anchor
    for g, d, _, finish in (original, anchor):
        for left in dict.fromkeys(gates(g, h)):
            yield left, d, False, finish
        for right in dict.fromkeys(downs(d, h, i)):
            yield g, right, False, finish
