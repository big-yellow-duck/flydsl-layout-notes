"""Balance K16 row fragments when the expert tile is wider than two per wave."""

from itertools import product

from commit_shapes import (
    DOUBLE,
    EARLY,
    GRID,
    MASKED,
    PACK_OUT,
    REUSE,
    SCALE_LANES,
    SHIFT,
    STATIC,
    TIE,
    VECTORS,
    WHOLE,
    XOR,
)
from common import SHAPES
from drain_sweep import collect
from finish_codes import setup
from fuse import commit
from late_rows import anchors
from tune import incompatible
from uneven import BANDS, mapping
from uneven import SHIFT as WAVES


def geometries(mean):
    # When a three-wave row group gets nine fragments, it can fill
    # three per wave. The tenth fragment requires room for four in one
    # wave. All three waves must keep taking part in the panel loads.
    if mean < 56:
        return
    for size, groups in (
        (80, 2),
        (96, 2),
        (112, 2),
        (112, 3),
        (128, 3),
        (144, 3),
        (144, 4),
        (160, 3),
        (160, 4),
        (176, 3),
        (176, 4),
        (192, 4),
        (208, 4),
        (224, 4),
        (240, 4),
    ):
        if mean < 100 and size > 128 or mean >= 100 and size < 112:
            continue
        if mean >= 192 and size < 144 or mean < 144 and size > 192:
            continue
        gm = ((size // 16 + groups - 1) // groups) * 16
        if size == gm * groups:
            continue
        assert gm in (48, 64)
        yield size, groups, gm


def validate():
    tables = {g for avg in (64, 80, 128, 160, 256, 512) for g in geometries(avg)}
    checked = 0
    for (bm, count, maximum), policy in product(sorted(tables), (1, 3)):
        for rows in range(1, bm + 1):
            actual = []
            tiles = []
            for start, end in mapping(rows, bm, count, policy):
                live = max(0, end - start)
                actual.extend(range(start, end))
                height = 16 * ((live + 15) // 16)
                assert start % 16 == 0 and height <= maximum and start + height <= bm
                tiles.extend(range(start, start + height, 16))
            assert sorted(actual) == list(range(rows))
            assert sorted(tiles) == list(range(0, rows, 16))
            checked += 1
    return checked


def variants(gate, h, i, mean):
    n, k = (i, h) if gate else (h, i)
    bn, gn = (64, 16) if gate else (128, 32)
    if n % bn:
        return
    flags = XOR | TIE | MASKED | EARLY | STATIC | PACK_OUT | SCALE_LANES
    if gate:
        flags |= (3 << 47) | GRID | SHIFT
    for bm, waves, gm in geometries(mean):
        nt = 32 * waves * (bn // gn)
        assert nt <= 512 and nt >= 256
        for bk in (64, 128):
            if k % bk:
                continue
            for style, merge in ((1, 0), (1, 1), (1, 2), (3, 0), (3, 3)):
                tag = VECTORS | (1 + style * 4 + merge) << BANDS | waves << WAVES
                programs = [(flags, tag | 1 | 6 << 70)]
                if style == 1 and merge in (0, 2):
                    programs.extend(
                        (
                            (flags | REUSE, tag | 1 | 2 << 70),
                            (flags ^ MASKED, tag | WHOLE | 1 | 6 << 70),
                        )
                    )
                if style == 1 and merge == 0 and bk == 64:
                    programs.append((flags | DOUBLE, tag | 2 | 6 << 70))
                for f, u in programs:
                    if (bm + 128) * bk * (2 if f & DOUBLE else 1) > 62 * 1024:
                        continue
                    tile = bm, bn, bk, gm, gn, f, u
                    if gate:
                        yield commit(tile, 5, True)
                    else:
                        yield collect(tile, 12, bn if n % (2 * bn) else 2 * bn)


def options(table, model, m):
    h, i, experts, top = SHAPES[model]
    mean = m * top / experts
    if mean < 56 or (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    yield g, d, False, post
    final = setup(post, h, experts)
    for a in variants(True, h, i, mean):
        if not incompatible(SHAPES[model], (a, d, False, final)):
            yield a, d, False, final
    for b in variants(False, h, i, mean):
        if not incompatible(SHAPES[model], (g, b, False, final)):
            yield g, b, False, final


if __name__ == "__main__":
    print(validate(), "expert tails checked")
