"""Let a wave convert one row, pair K8 stores and group adjacent waves."""

from common import SHAPES


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    if direct or min(gate[0], down[0]) < 2:
        return
    before = post >> 13 & 31
    after = post >> 8 & 31
    front = post >> 18
    h, _, _, top = SHAPES[model]
    r = m * top
    present = r <= 16384 or ((front - 1) & 16 and min(gate[0], down[0]) >= 16)
    merged = front and (front - 1) & 8 and present
    bands = len(gate) == 7 and ((gate[5] >> 36) & 2047 or gate[6] & (1 << 31))
    metadata = len(down) == 7 and down[5] >> 62
    prefix = post & ~(1023 << 8)
    for style in range(17, 32):
        if not (bands or metadata):
            yield gate, down, False, prefix | (before << 13) | (style << 8)
        if not merged and (style % 4 < 3 or h <= 2048):
            yield gate, down, False, prefix | (style << 13) | (after << 8)
            if not (bands or metadata):
                yield gate, down, False, prefix | (style << 13) | (style << 8)
