"""Transfer a K128 scale bank and contiguous WMMA reads to 64–80 routes per expert."""

from functools import cache

from bias import encode
from common import SHAPES
from drain_sweep import collect
from finish_codes import setup
from fuse import commit
from late_rows import ROOT, anchors, threads
from outcomes import passed
from phase import encode as rotate
from records import materialize
from tune import incompatible, restore, rows

HINTS = 127 << 117
STAGE = rotate(1023)
BANK = 1 << 62
SWIZZLE = 31 << 152
ORDER = 31 << 79
TRANSFER = 7 << 11
ISSUE = (3 << 7) | TRANSFER
FETCH = 3 << 14
TILES = (
    (48, 16),
    (64, 16),
    (80, 16),
    (96, 16),
    (64, 32),
    (96, 32),
    (96, 48),
    (128, 32),
    (128, 64),
)


@cache
def seeds():
    # Both selected row tiles passed a 144-pair retest on the reference card.
    with materialize(ROOT / "results") as (paths, _):
        data = rows(paths["boundary-check"])
        next(data)
        table = {r["model"]: r for r in data}
        result = []
        for model, ordinal in (("Qwen4", 3), ("Qwen3.8", 13)):
            run = table[model]["runs"][ordinal]
            assert run["kind"] == "both" and passed(run)
            g, d, direct, _ = restore(run["plan"])
            assert (
                not direct
                and g[:5] == (48, 64, 128, 16, 16)
                and d[:5] == (48, 128, 128, 16, 32)
            )
            result.append((g, d))
        return result


def gates(k):
    for bm, gm in TILES:
        for j, (gate, _) in enumerate(seeds()):
            f, u = gate[5:]
            assert u & BANK and k % 256 == 0
            raw = u & ~(STAGE | SWIZZLE | HINTS | ORDER | TRANSFER | BANK)
            # Two adjacent K128 panels occupy one 16-byte scale vector.
            for bk in (64, 128):
                if bk == 64 and gm == 16 and bm not in (64, 80):
                    continue
                for phase, skew in (
                    (0, 0),
                    (4, 1),
                    (21, 4),
                    (424, 1),
                    (424, 4),
                    (424, -1),
                    (0, -1),
                ):
                    if phase == 0 and j == 0 and skew < 0:
                        continue
                    tag = raw | rotate(phase)
                    if skew >= 0:
                        assert (bm + 128) * bk + 128 * (k // 16) < 64 * 1024
                        tag |= BANK | (skew << 152) | ((2 if bk == 64 else 1) << 11)
                    flags = f | ((2 << 57) if gm > 16 else 0)
                    tile = bm, 64, bk, gm, 16, flags, tag
                    # Over sixteen waves is intentional for a one-pass expert.
                    assert threads(tile) <= 1024
                    for mode in (4 + j, 0):
                        t = commit(tile, mode, True) if mode else tile
                        yield t
                        if j and mode and phase in (0, 21, 424):
                            yield encode(t, 6)


def downs(k):
    for bm, gm in TILES:
        for j, (_, down) in enumerate(seeds()):
            f, u = down[5:]
            raw = u & ~(HINTS | ORDER | (3 << 47))
            flags = (f & ~(1023 << 17)) | ((2 << 57) if gm > 16 else 0)
            for bk in (64, 128):
                if k % bk:
                    continue
                for issue in (0, 4, 18):
                    if issue and gm > 16 and j:
                        continue
                    tag = raw & ~ISSUE
                    if issue:
                        tag |= (((issue - 1) // 8 + 1) << 7) | (((issue - 1) % 8) << 11)
                    tile = bm, 128, bk, gm, 32, flags, tag
                    assert threads(tile) <= 1024
                    yield collect(tile, 12 if not j else 8, 128 if not j else 0)
                    if j and issue == 0:
                        yield collect(encode(tile, 6), 11, 128)
                    if issue == 0 or not j:
                        yield tile


def options(table, model, m):
    h, i, e, top = SHAPES[model]
    if not 64 * e <= m * top <= 80 * e:
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    yield g, d, direct, post
    finish = setup(post, h, e)
    for a in dict.fromkeys(gates(h)):
        plan = a, d, False, finish
        if not incompatible(SHAPES[model], plan):
            yield plan
    for b in dict.fromkeys(downs(i)):
        plan = g, b, False, finish
        if not incompatible(SHAPES[model], plan):
            yield plan
