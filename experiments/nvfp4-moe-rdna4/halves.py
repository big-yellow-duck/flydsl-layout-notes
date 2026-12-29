"""Share K16 block scales between the two groups of lanes in a wave."""

from common import RESULTS, SHAPES
from confirm import decisions
from extensions import BANDS, OUTPUT, PROMPTS
from panels import valid


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    name = next(key for key, value in SHAPES.items() if value == shape)
    table = decisions(RESULTS / "selected.jsonl")
    earlier = [table[name, m][1][not gate] for m in (*PROMPTS, 128)]
    for tile in dict.fromkeys([*earlier, *tiles[:9]]):
        if len(tile) != 7:
            continue
        bm, bn, bk, gm, gn, flags, u = tile
        if bk < 64 or k % bk or flags & (2 | 32 | 64 | (1 << 54)):
            continue
        if u & ((3 << 9) | (511 << 17)) or u >> 27:
            continue
        flags = (flags & ~(OUTPUT | BANDS)) | 4096
        for mode in range(1, 8):
            if mode < 4 and not gate and gn % 32:
                continue
            if mode >= 4 and bk < 128:
                continue
            for cache, pair in ((0, False), (5, False), (0, True)):
                f = (flags & ~(7 << 33)) | (cache << 33)
                code = u | (mode << 84) | (int(pair) << 63)
                cfg = bm, bn, bk, gm, gn, f, code
                if valid(gate, n, k, cfg):
                    yield cfg
