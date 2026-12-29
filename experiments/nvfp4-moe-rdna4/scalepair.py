"""Convert adjacent E4M3 scale bytes with a single register-pair instruction."""

from common import RESULTS, SHAPES
from confirm import decisions
from extensions import BANDS, OUTPUT, PROMPTS
from panels import valid


def layouts(shape, gate, tiles):
    name = next(key for key, value in SHAPES.items() if value == shape)
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    table = decisions(RESULTS / "fourteenth.jsonl")
    prior = [table[name, m][1][not gate] for m in (*PROMPTS, 128)]
    for tile in dict.fromkeys([*prior, *tiles[:10]]):
        if len(tile) != 7:
            continue
        bm, bn, bk, gm, gn, flags, u = tile
        if bk < 64 or u >> 17 or flags & (32 | (1 << 54)):
            continue
        flags = (flags & ~(OUTPUT | BANDS)) | 4096
        # Test the same instruction under different register allocation
        # constraints, masking and reuse of the final scale fragment.
        for pack in (0, 512, 1024):
            for bit in (0, 256, 1 << 51):
                f = ((flags & ~1536) | pack) ^ bit
                cfg = bm, bn, bk, gm, gn, f, u | (1 << 63)
                if valid(gate, n, k, cfg):
                    yield cfg
