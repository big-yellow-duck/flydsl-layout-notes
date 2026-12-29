"""Vary how one workgroup packs and scans the descriptor and route counts."""

from common import SHAPES


def fits(routes, e, gm, dm):
    """For each nonempty expert, the first descriptor only needs one slot."""
    active = min(routes, e)

    def bits(rows):
        return (active + (routes - active) // rows).bit_length()

    return routes.bit_length() + bits(gm) + (0 if gm == dm else bits(dm)) <= 31


def options(table, model, m):
    g, d, direct, post = table[model, m][1]
    if direct or min(g[0], d[0]) <= 1:
        return
    h, _, e, top = SHAPES[model]
    routes = m * top
    if routes > 16384 and min(g[0], d[0]) < 16:
        return
    unit = 1 << 18
    start, finishing = divmod(post, unit)
    sparse = fits(routes, e, g[0], d[0])
    # Keep only the part of the launch that actually executes here. Above
    # 16,384 slots the long schedule needs room for the two 16-bit counts.
    origin = ((start - 1) % 16) if start else 15
    if routes > 16384:
        origin |= 16
    widths = [origin, origin ^ 4]
    if routes <= 8192:
        for nt in (256, 512, 1024):
            if e > nt or h // 8 > nt * 2:
                continue
            widths.append(12 + (nt // 128).bit_length() - 1)
    for idx, policy in enumerate(dict.fromkeys(widths)):
        nt = 128 << (policy % 4)
        if nt < e:
            continue
        if routes > nt * 32:
            policy &= ~4
        for mode in range(16) if idx == 0 else (0, 1, 2, 3, 6, 7, 10, 15):
            if mode & 1 and not sparse:
                continue
            key = policy | (mode << 5)
            yield g, d, False, ((key + 1) << 18) + finishing
