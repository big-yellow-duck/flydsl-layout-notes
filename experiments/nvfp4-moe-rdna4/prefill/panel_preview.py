"""Apply the frozen weight order to the preview's exact projection pair."""

from common import SHAPES
from locked_layout import RULES
from repack import prepare


def options(table, model, m):
    plan = table[model, m][1]
    gate, down, direct, _ = plan
    h, i, *_ = SHAPES[model]
    assert not direct and len(gate) == len(down) == 7
    layout = RULES[model]
    windows = down[5] >> 21 & 63 or 1
    assert not i % layout[0][0] and not h % (windows * layout[1][0])
    assert not h % layout[0][1] and not i % layout[1][1]
    yield plan
    yield prepare(plan, *layout)
