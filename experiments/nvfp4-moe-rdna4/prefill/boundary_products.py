"""Tune explicit K16 arithmetic on the two independently selected prefill pairs."""

from common import SHAPES
from panels import valid
from prompt_boundary import anchors, lead, start
from pulses import SHIFT, choices
from tune import incompatible

HINTS = 127 << 117
PAIRED = 216


def products(tile, gate, width):
    hints = tile[6] & HINTS
    base = *tile[:6], tile[6] & ~HINTS
    for t in choices(base, gate, width):
        yield *t[:6], t[6] | hints


def variants(base, gate, k):
    for item in products(base, gate, k):
        yield item
        style = item[6] >> SHIFT
        if style not in (2, 14, 20, 38, 56):
            continue
        for step in (item, lead(item, 1, 1), lead(item, 4, 1), lead(item, 5, 2)):
            yield step
            if step == item or style in (20, 56):
                for method in (2, 3, 4, 5):
                    yield *step[:6], step[6] | method << (PAIRED + 4)
        if gate:
            for phase in (0, 4, 16, 32 + 256 + 17):
                for rotation in (0, 1, 4, 11, 15):
                    yield start(item, phase, rotation)
        else:
            for windows in (1, 2, 4, 5, 8, 10, 16, 20):
                flags = item[5] & ~(63 << 21)
                if windows > 1:
                    flags |= windows << 21
                for layout in (0, 1 << 27):
                    yield *item[:5], flags, item[6] ^ layout


def options(table, model, m):
    if (model, m) not in anchors():
        return
    g, d, direct, post = anchors()[model, m]
    h, i = SHAPES[model][:2]
    assert not direct
    yield g, d, False, post
    for j, t in enumerate((g, d)):
        assert t[3:5] == (16, 16 if not j else 32)
        width, depth = (i, h) if not j else (h, i)
        for change in dict.fromkeys(variants(t, not j, depth)):
            if j and width % (change[1] * ((change[5] >> 21) & 63 or 1)):
                continue
            if not valid(not j, width, depth, change):
                continue
            plan = (g if j else change, change if j else d, False, post)
            if not incompatible(SHAPES[model], plan):
                yield plan
