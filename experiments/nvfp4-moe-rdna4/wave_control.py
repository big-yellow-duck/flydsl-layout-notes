"""Restore the original wave order while leaving the chosen tiles and stores in place."""

from itertools import product


def options(table, model, m):
    gate, down, direct, post = original = table[model, m][1]

    def layouts(tile):
        yield tile
        mask = 15 << 58
        if len(tile) == 7 and tile[6] & mask:
            yield (*tile[:6], tile[6] & ~mask)

    for g, d in product(layouts(gate), layouts(down)):
        if (g, d, direct, post) != original:
            yield g, d, direct, post
