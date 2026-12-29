"""Cache scales for an odd number of K panels without padding the checkpoint."""

from common import RESULTS, SHAPES
from extensions import BANDS, OUTPUT
from panels import valid
from rank import projections


def packets(k):
    """One prefix shorter than the unroll, then whole scale vectors."""
    for bk, u in ((64, 2), (64, 4), (128, 2)):
        steps, tail = divmod(k, bk)
        if tail or not steps % u or steps < u:
            continue
        yield bk, u


def layouts(shape, gate, tiles):
    if gate:
        return
    h, k = shape[:2]
    # Keep a 4-byte-aligned scale row. Each width is checked against
    # the real K. The original strided rows also work for down windows.
    for bk, unroll in packets(k):
        for bm, gm in (
            (16, 16),
            (32, 16),
            (32, 32),
            (48, 16),
            (64, 16),
            (64, 32),
            (96, 32),
            (128, 32),
            (128, 64),
        ):
            for bn, gn in (
                (64, 16),
                (64, 32),
                (128, 16),
                (128, 32),
                (128, 64),
                (256, 32),
            ):
                for wp, sp, mode, fetch in (
                    (5, 5, 4, 0),
                    (5, 0, 4, 0),
                    (0, 0, 4, 0),
                    (5, 5, 84, 0),
                    (5, 0, 20, 0),
                    (5, 0, 68, 2),
                    (1, 5, 68, 2),
                ):
                    f = 4612 | (wp << 30) | (sp << 33) | (mode << 47)
                    u = unroll | (1 << 28) | (fetch << 14)
                    for masked in (0, 256) if not fetch and mode == 4 else (256,):
                        cfg = bm, bn, bk, gm, gn, f | masked, u
                        if valid(False, h, k, cfg):
                            yield cfg


def options(table, model, m):
    h, _, _, _ = SHAPES[model]
    g, d, direct, post = table[model, m][1]
    if direct or (len(g) == 7 and (g[5] & (BANDS | 32) or (g[6] >> 31 & 1))):
        return
    if g[0] == 1 or d[0] <= 1:
        return
    finish = d[5] & OUTPUT if len(d) == 7 else 0
    parts = finish >> 21 or 1
    order = projections([RESULTS / "peel.jsonl"]).get((model, m, "down"), [])
    for cfg in order[:12]:
        yield g, cfg, False, post
        if h % (parts * cfg[1]):
            continue
        for output in dict.fromkeys(
            (finish, (parts if parts > 1 else 0) << 21 | 1 << 17)
        ):
            if not output:
                continue
            flags = cfg[5] | output
            yield g, (*cfg[:5], flags, cfg[6]), False, post
            if cfg[4] % 32 == 0 and cfg in order[:6]:
                yield g, (*cfg[:5], flags, cfg[6] | (1 << 27)), False, post
