"""Group checkpoint reads along K without changing the physical weight layout."""

from common import SHAPES
from k_pairs import SHIFT as PAIRS
from k_pairs import choices
from late_rows import anchors
from tune import incompatible

RUN = 1 << 171
SCALES = 1 << 28


def stages(width, bk, length):
    """Replay the prologue, main loop and last iterations in the kernel."""
    steps = width // bk
    yield 0, 0
    for loop in range((steps - 1) // length):
        for phase in range(1, length + 1):
            yield loop * length + phase, phase
    for phase in range(1, (steps - 1) % length + 1):
        yield (steps - 1) // length * length + phase, phase


def validate():
    # A delay slot must be written before use, consumed only once, and
    # empty again when that lane starts reading the next group of panels.
    total = 0
    for width in sorted({w for dims in SHAPES.values() for w in dims[:2]}):
        for bk in (64, 128):
            for length in (2, 4):
                if width % (bk * length):
                    continue
                for lane in range(bk // 32):
                    slots = {}
                    for stage, phase in stages(width, bk, length):
                        if not phase % length:
                            assert not slots
                            for pos in range(length):
                                chunk = (stage + pos) * (bk // 32) + lane
                                assert chunk < width // 32
                                slots[pos] = chunk
                        assert slots.pop(phase % length) == stage * (bk // 32) + lane
                        total += 1
                    assert not slots
    return total


def variants(tile, gate, width):
    _, _, bk, _, _, f, u = tile
    if (
        bk not in (64, 128)
        or width % (2 * bk)
        or f & (16 | 32 | 64 | (3 << 54) | (1 << 61))
        or u >> 148
        or u
        & (
            (3 << 3)
            | (3 << 9)
            | (511 << 17)
            | (15 << 28)
            | (31 << 39)
            | (63 << 64)
            | (7 << 84)
            | (15 << 98)
            | (7 << 102)
            | (15 << 105)
            | (31 << 112)
        )
    ):
        return
    bases = [tile]
    paired = next(choices(tile, gate, width), None)
    if paired is not None:
        bases.append(paired)
        bases.append((*paired[:6], paired[6] + (24 << PAIRS)))
    for candidate in bases:
        for length in (2, 4):
            if width % (length * bk):
                continue
            code = (candidate[6] & ~7) | length
            for scales in (0, SCALES):
                if scales and (length * bk > 256 or code >> 62 & 1 or candidate[5] & 2):
                    continue
                tag = code | scales
                yield *candidate[:6], tag
                yield *candidate[:6], tag | RUN


def options(table, model, m):
    if (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    assert not direct
    yield g, d, False, post
    shape = SHAPES[model]
    for j, t in enumerate((g, d)):
        for candidate in variants(t, not j, shape[j]):
            plan = (g, candidate, False, post) if j else (candidate, d, False, post)
            if not incompatible(shape, plan):
                yield plan
