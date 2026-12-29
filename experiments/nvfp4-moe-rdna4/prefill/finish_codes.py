"""Combine exact exponent restoration with last-producer activation and reduction."""

from bias import encode
from common import SHAPES
from drain_sweep import collect
from fuse import commit, supported
from positions import control


def setup(current, h, e):
    front = current >> 18
    if not front or not ((front - 1) & 8) or 128 << ((front - 1) % 4) < max(e, h // 8):
        return (current & ((1 << 18) - 1)) | (27 << 18)
    return current


def complete(plan, model):
    g, d, direct, post = plan
    if direct or not supported(g) or not supported(d):
        return
    h, _, e, _ = SHAPES[model]
    for tile in (g, d):
        tag = tile[6]
        if tag & ((3 << 9) | (3 << 91) | (7 << 84)) or tile[5] >> 55 & 3 == 3:
            return
    finish = setup(post, h, e)
    if finish != post:
        yield g, d, False, finish
    for code in (1, 2, 4, 5, 6, 7):
        yield encode(g, code), d, False, finish
        yield g, encode(d, code), False, finish
    threads = 32 * (g[0] // g[3]) * (g[1] // g[4])
    for mode in range(1, 7):
        span = (32, 16, 64)[(mode - 1) % 3]
        if threads % span:
            continue
        for code in (0, 2, 5, 6):
            yield commit(encode(g, code), mode, True), d, False, finish
    threads = 32 * (d[0] // d[3]) * (d[1] // d[4])
    for mode in (7, 8, 11, 12):
        width = 1 << ((mode - 1) % 4)
        if d[1] % width or threads % (d[1] // width):
            continue
        for packets in (0, 1, 2, 4):
            stripe = d[1] * packets
            if stripe and h % stripe:
                continue
            for code in (0, 2, 5, 6):
                yield g, collect(encode(d, code), mode, stripe), False, finish


def options(table, model, m):
    base = table[model, m][1]
    yield from complete(control(base) or base, model)
