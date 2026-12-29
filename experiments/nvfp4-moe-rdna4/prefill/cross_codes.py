"""Cross the fastest compatible gate and down proposals on identical routing."""

from common import SHAPES
from finish_codes import setup
from positions import control
from tune import incompatible


def options(table, model, m, trials):
    base = table[model, m][1]
    g, d, direct, post = control(base) or base
    h, _, e, _ = SHAPES[model]
    schedule = setup(post, h, e)
    choices = trials.get((model, m), [])
    gates = list(
        dict.fromkeys(
            a for a, b, _, s in choices if b == d and a != g and s == schedule
        )
    )
    downs = list(
        dict.fromkeys(
            b for a, b, _, s in choices if a == g and b != d and s == schedule
        )
    )
    if direct or not gates or not downs:
        return
    for a in [g, *gates[:7]]:
        for b in [d, *downs[:7]]:
            p = a, b, False, schedule
            if not incompatible(SHAPES[model], p):
                yield p
