"""Transpose 2, 4 or 8 rows across lanes in the wave before BF16 output."""

from common import RESULTS, SHAPES
from confirm import decisions
from extensions import BANDS, OUTPUT
from panels import valid


def layouts(shape, gate, tiles):
    table = decisions(RESULTS / "selected.jsonl")
    model = next(m for m, dims in SHAPES.items() if dims == shape)
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    candidates = []
    for m in (128, 256, 512, 1024, 2048, 4096, 8192):
        tile = table[model, m][1][not gate]
        if len(tile) == 7 and not tile[6] & (511 << 17):
            candidates.append(tile)
    candidates.extend(tiles[:6])
    for bm, gm, bk in (
        (48, 16, 128),
        (64, 16, 128),
        (64, 32, 64),
        (96, 48, 128),
        (128, 64, 64),
    ):
        template = (bm, 64 if gate else 128, bk, gm, 16 if gate else 32)
        f = 4612 | ((71 if gate else 68) << 47) | (5 << 30)
        candidates.append((*template, f, 1))
    for bm, bn, bk, gm, gn, flags, u in candidates:
        flags &= ~(BANDS | OUTPUT)
        if flags & (32 | 1 << 54 | 1 << 62) or u & (
            (1 << 27) | (1 << 31) | (511 << 17)
        ):
            continue
        for vec in (1, 2, 3):
            for mask in (flags & 256, (flags ^ 256) & 256):
                for rounding in (1, 0):
                    f = (flags & ~(256 | (1 << 53))) | mask | (rounding << 53)
                    if not mask and u >> 14 & 3 == 1:
                        continue
                    cfg = bm, bn, bk, gm, gn, f, u | (vec << 73)
                    if valid(gate, n, k, cfg):
                        yield cfg
