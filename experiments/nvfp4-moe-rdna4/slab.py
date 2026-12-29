"""Write K slices consecutively while quantizing the FP8 activation rows."""

from common import SHAPES
from extensions import BANDS

WIDTHS = (64, 128, 256, 512, 32)


def layouts(cfg, width):
    if len(cfg) != 7:
        return
    flags, u = cfg[5:]
    if u & ((511 << 17) | (63 << 64) | (15 << 87)) or flags & (1 << 61):
        return
    for mode in range(1, 16):
        span = WIDTHS[(mode - 1) % 5]
        if width % span or width == span:
            continue
        if mode in range(6, 11) and width // span % 2:
            continue
        yield *cfg[:6], u | (mode << 87)


def style(n):
    return n if 1 <= n <= 16 else 8


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    if direct:
        return
    h, i, _, _ = SHAPES[model]
    left = list(layouts(gate, h))
    right = list(layouts(down, i))
    if len(gate) == 7 and (gate[5] & (BANDS | 32) or (gate[6] >> 31) & 1):
        right = []
    if len(down) == 7 and down[5] & (1 << 62):
        right = []
    group = post >> 18
    if group and (group - 1) & 8:
        group -= 8
    token = style((post >> 13) & 31) << 13
    route = style((post >> 8) & 31) << 8
    for g in left:
        yield g, down, False, (group << 18) | token | (post & 8191)
    for d in right:
        yield gate, d, False, (post & ~(31 << 8)) | route
    for g, d in zip(left[:3], right[:3], strict=False):
        yield g, d, False, (group << 18) | token | route | (post & 255)
