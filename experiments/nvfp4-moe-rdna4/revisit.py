"""Re-evaluate earlier strong layouts with the final store and traversal choices."""

from collections import Counter

from ablate import supported
from common import SHAPES
from cyclic import rotate, schedules
from extensions import carry_store
from pairing import fit, plain, split
from rank import canonical
from selection import effective, schedule


def refresh(tile, incumbent, width):
    """Keep the original row/column ownership and change only the memory policy."""
    if len(tile) != 7 or len(incumbent) != 7:
        return
    flags, mode = tile[5:]
    if flags & (32 | 1 << 54) or mode & ((63 << 64) | (1 << 31)):
        return
    stored = carry_store(tile, incumbent)
    yield stored
    if mode >> 112 & 31:
        return
    current = incumbent[6]
    if current >> 112 & 31:
        return
    phase = current >> 39 & 31
    if phase and phase in schedules(stored, width):
        yield rotate(stored, phase)
        yield rotate(tile, phase)


def ranked_tiles(candidates, incumbent, width):
    # Keep the best observed auxiliary stages for each tile. Limit variants
    # that differ exclusively in load placement on just one workgroup shape.
    seen, volume = set(), Counter()
    for _, (tile, post) in candidates:
        if tile in seen or volume[tile[:5]] >= 4:
            continue
        seen.add(tile)
        volume[tile[:5]] += 1
        for candidate in dict.fromkeys(refresh(tile, incumbent, width)):
            if candidate != tile:
                yield candidate, post


def choices(batches, anchor, model, m, count):
    if not plain(anchor):
        return []
    h, i, e, top = shape = SHAPES[model]
    case = m, h, e, i, top

    def key(p):
        return effective(case, schedule(p, shape))

    tested = {key(p) for batch in batches for p in batch}
    tested.add(key(anchor))
    (g, pre), (d, post) = split(anchor)
    left, right = fit(batches)

    def proposals():
        # Each replacement runs next to the existing other half. Include
        # both the new and original conversion policy for that projection.
        for side, pool, ref, k in ((0, left, g, h), (1, right, d, i)):
            kept = 0
            for tile, style in ranked_tiles(pool, ref, k):
                if side:
                    plans = [(g, tile, False, pre | style)]
                    # A row converter selected by a hint or a slab has
                    # a prescribed output format. Keep that converter.
                    if not tile[6] & ((15 << 87) | (127 << 117)):
                        plans.append(
                            (g, tile, False, pre | (post & ~255) | (style & 255))
                        )
                else:
                    plans = [
                        (tile, d, False, style | post),
                        (tile, d, False, pre | post),
                    ]
                for p in plans:
                    p = canonical(p)
                    if supported(shape, p) and key(p) not in tested:
                        yield p
                        tested.add(key(p))
                        kept += 1
                if kept >= count // 2:
                    break

    return list(proposals())[:count]


def options(table, model, m, study):
    """Keep the associated conversion and scheduling when crossing the finalists."""
    anchor = table[model, m][1]
    if not plain(anchor):
        return
    panels = [split(p) for p in study.get((model, m), []) if plain(p)]
    left = list(dict.fromkeys(g for g, _ in panels))[:6]
    right = list(dict.fromkeys(d for _, d in panels))[:6]
    for g, pre in left:
        for d, post in right:
            plan = g, d, False, pre | post
            if supported(SHAPES[model], plan):
                yield plan
