"""Cross all three read policies on the retained tiles at the prefill transition."""

from itertools import product

from common import RESULTS, SHAPES
from confirm import decisions
from extensions import BANDS, OUTPUT
from panels import valid


def layouts(shape, gate, tiles):
    name = next(n for n, dims in SHAPES.items() if shape == dims)
    table = decisions(RESULTS / "selected.jsonl")
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    key = 511 << 27
    seen = set()
    for m in (256, 512, 1024, 128):
        cfg = table[name, m][1][not gate]
        if len(cfg) < 7:
            continue
        # Treat the same tile with different output windows as a single
        # candidate until it runs beside the actual reducer.
        bm, bn, bk, gm, gn, flags, unroll = cfg
        template = (*cfg[:5], flags & ~(BANDS | OUTPUT | 64 | key), unroll)
        if template in seen or not valid(gate, n, k, template):
            continue
        seen.add(template)
        for a, w, s in product(range(7), repeat=3):
            if m >= 1024 and a != 0:
                continue
            if m < 256 and (a or s not in (0, w)):
                continue
            flags = template[5] | (a << 27) | (w << 30) | (s << 33)
            yield bm, bn, bk, gm, gn, flags, unroll
    # Some projections only use split-K waves in this range. Keep the same
    # comparison available on one staged candidate for these cases.
    if not seen:
        bm, bn = (64, 64) if gate else (48, 128)
        gn = 16 if gate else 32
        bk = 128 if k % 128 == 0 else 64
        for a, w, s in product((0, 1, 5), range(7), range(7)):
            flags = 4868 | (a << 27) | (w << 30) | (s << 33)
            yield bm, bn, bk, 16, gn, flags, 1
