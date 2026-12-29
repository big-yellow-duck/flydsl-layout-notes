"""Test finishing a row in its last producer workgroup."""

OFFSET = 144
ORDER = 1023 << 17


def supported(tile):
    if len(tile) != 7:
        return False
    flags, code = tile[5:]
    # The experiment operates on one static set of row descriptors.
    return not (
        flags & (32 | (2047 << 36) | (3 << 54))
        or (code >> 17 & 511)
        or (code >> 31 & 1)
        or (code >> 64 & 63)
        or (code >> 87 & 15)
        or (code >> 91 & 3)
        or (code >> 98 & 15)
        or (code >> 117 & 127)
    )


def commit(tile, mode, gate):
    bm, bn, bk, gm, gn, flags, code = tile
    if not gate:
        # Partial rows remain in original route order. The reducer reads
        # naturally ordered contiguous columns when it sees the last slot.
        flags &= ~ORDER
        code &= ~((1 << 27) | (3 << 47))
    return bm, bn, bk, gm, gn, flags, code | mode << OFFSET


def candidates(plan, model):
    gate, down, direct, finish = plan
    if direct or not (supported(gate) and supported(down)):
        return
    gm, gn = gate[3:5]
    bm, bn = gate[:2]
    nt = 32 * (bm // gm) * (bn // gn)
    for mode, span in ((1, 32), (2, 16), (3, 64)):
        if nt % span == 0:
            yield commit(gate, mode, True), down, False, finish
    bm, bn, _, gm, gn, _, _ = down
    nt = 32 * (bm // gm) * (bn // gn)
    for mode in (1, 2, 3, 4):
        width = 1 << (mode - 1)
        if bn % width == 0 and nt % (bn // width) == 0:
            yield gate, commit(down, mode, False), False, finish


def options(table, model, m):
    yield from candidates(table[model, m][1], model)
