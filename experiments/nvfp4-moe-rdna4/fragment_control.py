"""Keep the retained wave tile and undo only its K16 fragment ordering."""


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    field = 31 << 49
    if len(gate) == 7 and gate[6] & field:
        yield (*gate[:6], gate[6] & ~field), down, direct, post
    if len(down) == 7 and down[6] & field:
        yield gate, (*down[:6], down[6] & ~field), direct, post
