"""Apply the selected K16 schedule to just the active 16-row fragments."""

from commit_shapes import (
    EARLY,
    GRID,
    MASKED,
    PACK_OUT,
    REUSE,
    SCALE_LANES,
    SHIFT,
    STATIC,
    VECTORS,
    XOR,
)
from common import SHAPES
from drain_sweep import collect
from finish_codes import setup
from fixed_loop import SHIFT as HEIGHT
from fuse import commit
from late_rows import anchors
from ordered_reads import SHIFT as ORDER
from tune import incompatible
from uneven import BANDS, mapping


def geometries(mean):
    if mean <= 100:
        yield 64, 32
        yield 96, 32
        yield 96, 48
    if mean > 100:
        yield 128, 32
        yield 144, 48
        yield 192, 64
    if mean >= 160:
        yield 192, 48
        yield 256, 64
    yield 128, 64


def modes(gm):
    # Retain the ordinary GM address calculation on the final wave,
    # redistribute whole row fragments, or decide outside the K loop.
    yield 2, 0, 0
    yield 0, 5, 0
    yield 3, 0, 5 if gm == 32 else 6
    if gm == 64:
        yield 0, 7, 0


def validate():
    # The assembly uses fixed registers. A partial wave must touch
    # exactly its active registers from each column. With a split at
    # 32, the second invocation starts at register 16 of that column.
    total = 0
    shapes = {d for m in (64, 128, 160, 512) for d in geometries(m)}
    for bm, gm in sorted(shapes):
        groups = bm // gm
        for count in range(1, bm + 1):
            for flex, split, _ in modes(gm):
                if split:
                    ranges = mapping(count, bm, groups, 1)
                else:
                    size = gm
                    if flex == 3:
                        size = (
                            16
                            if count <= groups * 16
                            else min(gm, 32)
                            if count <= groups * 32
                            else gm
                        )
                    ranges = (
                        (j * size, min((j + 1) * size, count)) for j in range(groups)
                    )
                visited = []
                for start, stop in ranges:
                    if start >= stop:
                        continue
                    visited.extend(range(start, stop))
                    span = 16 * ((stop - start + 15) // 16)
                    if flex == 2 and span > 32 or flex == 3:
                        span = gm if flex == 2 else size
                    assert start % 16 == 0 and span <= gm and start + span <= bm
                    ranges_k = (
                        [(0, span)]
                        if split != 7 or span <= 32
                        else [(0, 32), (32, span - 32)]
                    )
                    indices = []
                    for first, live in ranges_k:
                        for col in range(2):
                            for j in range(live // 2):
                                index = col * (gm // 2) + first // 2 + j
                                assert 0 <= index < gm
                                indices.append(index)
                    assert sorted(indices) == [
                        c * (gm // 2) + j for c in range(2) for j in range(span // 2)
                    ]
                    total += 1
                assert visited == list(range(count))
    return total


def variants(gate, k, mean):
    bn, gn = (64, 16) if gate else (128, 32)
    flags = XOR | EARLY | MASKED | STATIC | PACK_OUT | SCALE_LANES | REUSE
    if gate:
        flags |= (3 << 47) | GRID | SHIFT
    for bm, gm in geometries(mean):
        for bk in (64, 128):
            if k % bk:
                continue
            for flex, split, loop in modes(gm):
                for policy in (66, 69, 70, 73):
                    if gm == 32 and policy == 69 or split == 7 and policy in (66, 73):
                        continue
                    u = (
                        1
                        | VECTORS
                        | (6 << 70)
                        | (split << BANDS)
                        | (loop << HEIGHT)
                        | ((128 + policy) << ORDER)
                    )
                    tile = bm, bn, bk, gm, gn, flags | (flex << 57), u
                    if gate:
                        yield commit(tile, 5, True)
                    else:
                        yield collect(
                            tile, 12 if mean > 100 else 8, 128 if mean > 100 else 0
                        )


def options(table, model, m):
    h, i, e, top = SHAPES[model]
    if (model, m) not in anchors() or m * top < 56 * e:
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    yield g, d, False, post
    finish = setup(post, h, e)
    for gate in (True, False):
        for tile in variants(gate, h if gate else i, m * top / e):
            plan = (tile, d, False, finish) if gate else (g, tile, False, finish)
            if not incompatible(SHAPES[model], plan):
                yield plan
