"""Write coefficients beside FP8 scales in sorted order during route conversion."""

from common import SHAPES
from extensions import BANDS, OUTPUT, PROMPTS

META = 1 << 62
INVERSE = 1 << 17


def options(table, model, m):
    g, _, direct, post = table[model, m][1]
    if direct or (len(g) == 7 and g[5] & BANDS):
        return
    i = SHAPES[model][1]
    candidates = {}
    for size in sorted(PROMPTS, key=lambda x: abs(x.bit_length() - m.bit_length())):
        tile = table[model, size][1][1]
        if len(tile) != 7:
            continue
        f, u = tile[5:]
        if f & (1 << 54) or u & (511 << 17):
            continue
        candidates.setdefault(tile[:5], tile)
    for j, down in enumerate(list(candidates.values())[:3]):
        flags, u = down[5:]
        # Exclude a row broadcast from this experiment, to isolate the pair read.
        u &= ~(3 << 14)
        red = post & 255
        if u & (1 << 27) and red % 16 < 2:
            red = 130
        original = (post >> 8) % 32
        one_wave = (i // 8 + 31) // 32
        styles = [original or 16, 1, 2, 3, 7, 16, 8] if j == 0 else [original or 16, 2]
        if one_wave in range(1, 7):
            styles.extend((one_wave, one_wave + 8))
        for early in (0, 1 << 51):
            for bits in dict.fromkeys((flags & OUTPUT, INVERSE, 0)):
                f = (flags & ~(OUTPUT | (1 << 51))) | META | bits | early
                for code in styles if bits == flags & OUTPUT else styles[:2]:
                    value = (post & ~8191) | (code << 8) | red
                    yield g, (*down[:5], f, u), False, value
