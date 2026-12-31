"""Offer order-preserving dot schedules across hardware and TP widths."""

from argparse import ArgumentParser
from pathlib import Path
from random import Random
from .wide_grid import inspect


def schedules(m, up, width, extra):
    from .ordered import Ordered

    rng = Random(67153 + width + up * 79 + m * 101)
    rows = [r for r in range(1, m + 1) if m % r == 0]

    def tile(r, c, w, cache, preload, first=0, store=0):
        return Ordered(
            rows=r,
            columns=c,
            waves=w,
            cache=cache,
            preload=preload,
            first=first if up else 0,
            store=store,
            sigmoid=3 if up else 0,
        )

    # Preserve the ordering of the stock wave. Vary independent output
    # rows and columns to expose more in-flight reads without splitting K.
    r = m if m < 4 or not up else (2 if m % 2 == 0 else 1)
    yield tile(r, 1, 1 if up else 4, 6, int(not up))
    for r in (m, *rows[:-1]):
        for cache in (0, 6, 1):
            for w in (1, 2) if up else (2, 4):
                yield tile(r, 1, w, cache, int(not up), 1)
        if up:
            for w in (1, 4):
                yield tile(r, 1, w, 0, 1, 1)
                yield tile(r, 1, w, 3, 0)
            if r <= 2:
                yield tile(r, 2, 1, 0, 0, 1)
        else:
            for c in (1, 2, 4):
                yield tile(r, c, 1, 0, 0)
                yield tile(r, c, 8, 6, 1)
    for i in range(extra):
        r = rng.choice(rows + [m])
        c = rng.choice((1, 1, 1, 2) if up else (1, 1, 2, 4))
        if r * c > 6:
            c = 1
        yield tile(
            r,
            c,
            rng.choice((1, 1, 2, 4, 8)),
            rng.choice((0, 0, 1, 3, 6)),
            rng.randrange(2),
            rng.randrange(2),
            rng.choice((0, 0, 3, 1)),
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--arch", choices=("gfx1151", "gfx1100", "gfx1201"), required=True)
    p.add_argument("--tp", type=int, choices=(1, 2), required=True)
    p.add_argument("--ms", type=int, nargs="+")
    p.add_argument("--extra", type=int, default=24)
    p.add_argument("--both", action="store_true")
    p.add_argument("--plan", type=Path)
    a = p.parse_args()
    if a.ms is None:
        a.ms = list(range(1, dict(gfx1100=6, gfx1201=5, gfx1151=6)[a.arch]))
    inspect(a, ordered=True)
