"""Tune a prefill crossover with matched one-component trials and a joint retest."""

from itertools import product
from random import Random

import batch
import compact
import join
import route_cache
import zero
from ablate import supported
from common import SHAPES
from extensions import OUTPUT
from panels import valid
from rank import unique
from retention import request

MASK = 256
LANE = 4096
PAIRS = 3 << 59
ORDER = 1 << 17
LOW = (1 << 13) - 1


def gates(h, i):
    """Start at the best BK128 gates and make the neighboring groups disagree on K."""
    for bm, distance, span, code in product(
        (48, 64), (0, 1, 2), (1, 2), (0, 4, 6, 11, 12, 16)
    ):
        if h % (128 * span):
            continue
        u = span | ((span - 1) << 28) | (distance << 29) | (code << 39)
        for epilogue, scales, store in (
            (0, 5, 3),
            (0, 5, 7),
            (71, 0, 3),
            (71, 5, 3),
            (91, 5, 7),
        ):
            flags = 4 | MASK | LANE | (5 << 30) | (scales << 33) | (epilogue << 47)
            tile = bm, 64, 128, 16, 16, flags, u | (store << 44)
            if valid(True, i, h, tile):
                yield tile


def downs(h, i):
    """Match the last K slice, BF16 store granularity and route order."""
    for bm, bn, gn in ((32, 64, 16), (48, 128, 32), (32, 128, 32), (48, 64, 16)):
        for bk, hint, inverse, packed in product(
            (128, 256), (3, 7), (0, ORDER), (0, 1)
        ):
            if packed and gn < 32:
                continue
            mode = 1 | (packed << 27) | (hint << 44)
            for ep, flags, bits in (
                (80, 0, 0),
                (80, LANE, 0),
                (80, LANE | 512, 0),
                (76, LANE | 512 | (5 << 33), 0),
                (76, LANE | (5 << 33), 2 << 14),
                (68, LANE | PAIRS | 2048, 0),
            ):
                if flags & PAIRS and i % bk:
                    continue
                f = 4 | inverse | MASK | flags | (5 << 30) | (ep << 47)
                for tail in (0, 1, 6, 7) if i % bk else (0,):
                    if tail & 1 and i % 128:
                        continue
                    tile = bm, bn, bk, 16, gn, f, mode | bits | (tail << 109)
                    if valid(False, h, i + (-i % bk), tile):
                        yield tile


def windowed(tile, count):
    # Keep the original expert order and shorten the live contribution buffer.
    flags = (tile[5] & ~(63 << 21)) | (count << 21)
    return *tile[:5], flags, tile[6]


def window_counts(model, m):
    # 2,560 columns in 20 groups of 128 or 2,816 in 22 groups.
    # Every window must end on a complete output tile.
    if (model, m) == ("Gemma4", 512):
        return 0, 2, 11, 22
    assert (model, m) == ("Qwen3.8", 2048)
    return 0, 2, 4, 5, 10


def components(table, model, m):
    g, d, direct, post = table[model, m][1]
    h, i = SHAPES[model][:2]
    slices = (d[5] >> 21) & 63
    assert not direct and len(g) == len(d) == 7
    assert not d[5] & (OUTPUT ^ (ORDER | 63 << 21))
    if slices:
        for count in window_counts(model, m):
            yield g, windowed(d, count), False, post
    for source in (compact, batch, join, zero, route_cache):
        for new_g, new_d, _, t in source.options(table, model, m):
            if new_g == g and (new_d == d or new_d[6] >> 117):
                yield new_g, new_d, False, t
    for code in range(1, 17):
        yield g, d, False, (post & ~(31 << 8)) | (code << 8)
        yield g, d, False, (post & ~(31 << 13)) | (code << 13)
    for tile in gates(h, i):
        yield tile, d, False, post
    for tile in downs(h, i):
        if slices:
            # Test every shape with the incumbent footprint. Test the two
            # closest alternatives on 48-row tiles with BK = 128.
            yield g, windowed(tile, slices), False, post
            if tile[0] == 48 and tile[2] == 128:
                for count in (0, window_counts(model, m)[-2]):
                    yield g, windowed(tile, count), False, post
        else:
            yield g, tile, False, post
    for store in (3, 7):
        for hint in range(7):
            yield request(g, store, inputs=hint), d, False, post
            yield g, request(d, store, inputs=hint), False, post


def combine(anchor, plans, model, m):
    """Recombine components only after ranking on the complete invocation."""
    g, d, _, post = anchor
    gates = unique((p[0] for p in plans if p[0] != g), 6)
    downs = unique((p[1] for p in plans if p[1] != d and not p[1][6] >> 117), 6)
    same = [p for p in plans if p[0] == g and p[1][:6] == d[:6]]
    setup = unique((p[3] & ~LOW for p in same), 4)
    finish = unique((p[3] & 255 for p in same), 4)
    route = unique(((p[3] & (31 << 8), p[1][6] >> 117) for p in same), 4)
    setup = list(dict.fromkeys([*setup, post & ~LOW]))
    finish = list(dict.fromkeys([*finish, post & 255]))
    route = list(dict.fromkeys([*route, (post & (31 << 8), 0)]))
    gates = [g, *gates]
    downs = [d, *downs]
    for a, b in product(gates, downs):
        yield a, b, False, post
    for before, red, (between, hint) in product(setup, finish, route):
        yield g, (*d[:6], d[6] | (hint << 117)), False, before | between | red
    if d[5] & (63 << 21):
        for left, right, count in product(gates, downs[:5], window_counts(model, m)):
            yield left, windowed(right, count), False, post
    rng = Random(83 + m)
    for _ in range(360):
        a = rng.choice(gates)
        b = rng.choice(downs)
        between, hint = rng.choice(route)
        cfg = rng.choice(setup) | between | rng.choice(finish)
        yield a, (*b[:6], b[6] | (hint << 117)), False, cfg


def options(table, model, m, *studies):
    base = table[model, m][1]
    if not studies:
        yield from components(table, model, m)
        return
    for p in combine(base, studies[0][model, m], model, m):
        if supported(SHAPES[model], p):
            yield p
