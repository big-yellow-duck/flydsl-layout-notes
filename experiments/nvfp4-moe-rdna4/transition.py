"""Coordinate activation masking, scale sharing and K rotation near 32 live rows."""

from itertools import product

from ablate import unique
from common import SHAPES
from panels import valid

# Include the sparse Qwen3.8 and Inkling crossovers as well as the
# measured token counts closest to 32 live rows per expert.
CASES = {
    "Qwen4": (1024,),
    "Qwen3": (512,),
    "Qwen3.8": (256, 1024, 2048),
    "Inkling": (256, 512),
    "Gemma4": (512,),
}


def tile(gate, height, depth, shared, mask, rotation, profile):
    # Four waves across the output columns. Each has 16 routed rows.
    flags = 4 | 256 | (2 * shared) | (5 << 30) | (mask << 55)
    hints, fetch, store, distance, tie = profile
    flags |= (hints << 33) | (tie << 9)
    u = 1 | (rotation << 39) | (store << 44) | (distance << 29)
    if gate:
        flags |= 4096 | (71 << 47)
        return height, 64, depth, 16, 16, flags, u
    flags |= 1 << 17  # keep the output in expert order for this comparison
    if fetch:
        u |= (fetch << 14) | (1 << 16) | (1 << 27)
    else:
        flags |= (16 << 47) | 4096
    return height, 128, depth, 16, 32, flags, u


def profiles(gate):
    if gate:
        yield from (
            (0, 0, 3, 0, 1),
            (0, 0, 7, 0, 1),
            (5, 0, 7, 0, 0),
            (5, 0, 3, 1, 0),
        )
    else:
        yield from (
            (0, 0, 3, 0, 1),
            (5, 1, 7, 0, 0),
            (0, 2, 3, 0, 1),
            (5, 1, 3, 1, 0),
        )


def paired(k, gate, height, profile, rotation):
    # A cached scale vector covers two consecutive panels. These rotations
    # start at an even panel and wrap after an even number of panels.
    depth = 128 if k % 256 == 0 else 64
    assert k % (depth * 2) == 0 and not profile[3]
    cfg = tile(gate, height, depth, 0, 0, rotation, profile)
    return *cfg[:6], (cfg[6] - 1) | 2 | (1 << 28)


def candidates(model, gate):
    h, i = SHAPES[model][:2]
    n, k = (i, h) if gate else (h, i)
    # A complete panel is required for these shared scale loads.
    depth = 128 if k % 128 == 0 else 64
    heights = (48, 64) if gate else (32, 48, 64)
    for height, profile in product(heights, profiles(gate)):
        for rotation, shared, mask in product((0, 8, 12, 21), (0, 1), (0, 2, 3)):
            if rotation and not gate and k // depth < 4:
                continue
            cfg = tile(gate, height, depth, shared, mask, rotation, profile)
            if valid(gate, n, k, cfg):
                yield cfg
        if not profile[3] and k % 128 == 0:
            for rotation in (0, 4, 6, 8, 11, 12, 16):
                cfg = paired(k, gate, height, profile, rotation)
                if valid(gate, n, k, cfg):
                    yield cfg
    if gate:
        for height, rotation, store in product(heights, (6, 11, 12, 16), (3, 7)):
            cfg = paired(k, True, height, (5, 0, store, 0, 0), rotation)
            flags = (cfg[5] & ~(127 << 47)) | (91 << 47)
            yield *cfg[:5], flags, cfg[6]


def probes(model):
    h, i = SHAPES[model][:2]
    depth = 128 if i % 128 == 0 else 64
    for a, b in zip(profiles(True), profiles(False), strict=True):
        for height, mask, rotation in ((48, 0, 8), (64, 2, 12), (48, 3, 21)):
            yield (
                "transition",
                tile(True, height, 128, 1, mask, rotation, a),
                tile(False, height, depth, 1, mask, rotation, b),
            )
    for rotation in (6, 11, 12, 16):
        a = paired(h, True, 48, (5, 0, 7, 0, 0), rotation)
        b = tile(False, 48, depth, 0, 0, rotation, (5, 1, 7, 0, 0))
        if i % 128 == 0:
            b = paired(i, False, 48, (5, 1, 7, 0, 0), rotation)
        yield "adjacent scale groups", a, b


def components(model, anchor):
    g, d, direct, post = anchor
    assert len(g) == len(d) == 7 and not direct
    # Preserve the matched worklist and encoders. Sorted down output
    # uses a gather in the reducer, so keep this within the paired test.
    for a in candidates(model, True):
        yield a, d, False, post
    for b in candidates(model, False):
        yield g, b, False, post


def combine(anchor, ranking):
    g, d, _, post = anchor
    left = list(dict.fromkeys(a for a, b, _, _ in ranking if b == d))[:10]
    right = list(dict.fromkeys(b for a, b, _, _ in ranking if a == g))[:10]
    for a, b in product(left, right):
        yield a, b, False, post


def options(table, model, m, *trials):
    if m not in CASES[model]:
        return
    anchor = table[model, m][1]
    plans = (
        combine(anchor, trials[0][model, m]) if trials else components(model, anchor)
    )
    yield from unique(model, m, plans)
