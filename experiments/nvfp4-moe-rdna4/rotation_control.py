"""Hold each promoted graph fixed and turn off just its K rotation."""


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    # In the original rotation sweep, codes 1 through 24 live in five bits.
    field = 31 << 39
    if len(gate) == 7 and gate[6] & field:
        yield (*gate[:6], gate[6] & ~field), down, direct, post
    if len(down) == 7 and down[6] & field:
        yield gate, (*down[:6], down[6] & ~field), direct, post
