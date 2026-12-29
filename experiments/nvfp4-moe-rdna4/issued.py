"""Model issued dot and WMMA work from the route histogram and the selected schedule.

One unit represents a row times one K16 group for one output column.
The accounting includes K, slot and row padding. It omits the separate
instructions for conversion, block scales, activation and reduction.
"""


def ceildiv(n, d):
    return (n + d - 1) // d


def fragments(live, gm, trim):
    if trim >= 4:
        cap = (trim % 4 + 2) * 16
        assert cap < gm and trim <= 11
        if trim >= 8 and live <= cap - 16:
            return cap - 16
        return cap if live <= cap else gm
    if trim and gm > 16 and live <= 16:
        return 16
    if trim >= 2 and gm > 32 and live <= 32:
        return 32
    return gm


def panel(layout, rows, groups):
    """Replay row ownership for the active descriptor, including skipped waves."""
    bm, _, bk, gm, _ = layout[:5]
    short = getattr(layout, "short", ())
    if short and rows <= min(bm - 1, short[0]):
        return ceildiv(rows, short[3]) * short[3] * groups
    trim = getattr(layout, "trim", 0)
    waves = bm // gm
    height = fragments(ceildiv(rows, waves), gm, trim) if trim == 3 else gm
    block = bk // 16
    total = 0
    for wave in range(waves):
        base = wave * height
        tile = fragments(height if trim == 3 else rows - base, gm, trim)
        if base < rows:
            total += tile * groups
        elif getattr(layout, "lag", 0):
            if layout.placement > 1:
                delayed = (0, 1, 2, block)[layout.lag]
                total += (groups // block - 1) * delayed * gm
        elif getattr(layout, "full", False):
            # The last stage still skips a wave with no rows.
            total += tile * (groups - block)
    return total


def issued(projection, counts, k, top):
    op, layout = projection
    routes = sum(counts)
    groups = k // 16
    assert k % 16 == 0 and routes % top == 0
    if op in ("quant_dot", "quant_sum", "dot_sum"):
        if op == "dot_sum":
            vec, sub = layout
        else:
            vec, sub = layout[:2]
        padded = ceildiv(groups, vec * sub) * vec * sub
        if op == "quant_dot":
            return padded * routes
        width = 32 // sub
        slots = (
            ceildiv(top, width) * width
            if getattr(layout, "compact", False)
            else 1 << (top - 1).bit_length()
        )
        return padded * slots * (routes // top)
    bm = layout[0]
    if op in ("wave", "dot"):
        return sum(ceildiv(r, bm) for r in counts) * bm * groups
    total = 0
    for count in counts:
        for start in range(0, count, bm):
            rows = min(bm, count - start)
            if op == "striped":
                total += fragments(rows, bm, 2 if layout.adaptive else 0) * groups
            elif op in ("panel", "cooperative"):
                total += panel(layout, rows, groups)
            else:
                raise ValueError(op)
    assert total >= routes * groups
    return total


def utilization(preset, counts, h, i, top):
    gate, down, _ = preset
    gate_flops = issued(gate, counts, h, top) * 16 * (2 * i) * 2
    down_flops = issued(down, counts, i, top) * 16 * h * 2
    useful = 2 * sum(counts) * h * i
    assert gate_flops >= 2 * useful and down_flops >= useful
    return {
        "gate_fill_pct": 200 * useful / gate_flops,
        "down_fill_pct": 100 * useful / down_flops,
        "issued_flops": gate_flops + down_flops,
        "math_fill_pct": 300 * useful / (gate_flops + down_flops),
    }
