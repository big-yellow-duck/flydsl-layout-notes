"""Test FP32 rescaling orders and the tanh forms at the BF16 epilogue."""

from itertools import product


def encode(tile, code):
    if len(tile) == 7:
        if tile[6] & (511 << 17):
            return tile
        return *tile[:6], (tile[6] & ~(7 << 76)) | (code << 76)
    if len(tile) != 4:
        return tile
    a, key, c, d = tile
    if a >= 16 and key >= 100:
        return a, 100 + (((key - 100) & ~(7 << 29)) | (code << 29)), c, d
    if (a == 1 and d < 0) or (a == 0 and d > 0):
        mode = ((abs(d) - 1) & ~(7 << 31)) | (code << 31)
        return a, key, c, (mode + 1) * (-1 if d < 0 else 1)
    return tile


def options(table, model, m):
    for g, d, direct, post in dict.fromkeys(table[model, m]):
        for a, b in product(
            range(6 if model in ("Inkling", "Gemma4") else 2), range(5)
        ):
            yield encode(g, a), encode(d, b), direct, post
