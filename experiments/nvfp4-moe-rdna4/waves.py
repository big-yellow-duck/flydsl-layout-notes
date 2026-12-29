"""Change which waves handle the live rows of the final expert tile."""

from panels import valid


def owner(wave, block, rows, cols, code):
    if code % 2:
        r, c = wave % rows, wave // rows
    else:
        r, c = divmod(wave, cols)
    mode = code // 2
    if mode == 1:
        r = rows - 1 - r
    elif mode == 2:
        r = (r + c) % rows
    elif mode == 3:
        c = (c + r) % cols
    elif mode == 4:
        r = (r + block) % rows
    elif mode == 5:
        c = (c + block) % cols
    elif mode == 6:
        c = cols - 1 - c
    elif mode == 7:
        r = (r + rows // 2) % rows
    return r * cols + c


def maps(rows, cols):
    seen = set()
    for code in range(16):
        waves = range(rows * cols)
        key = tuple(
            tuple(owner(w, b, rows, cols, code) for w in waves) for b in (0, 1, 2)
        )
        assert all(sorted(mapping) == list(waves) for mapping in key)
        if code and key not in seen:
            yield code
        seen.add(key)


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    n, k = (i, h) if gate else (h, i)
    shapes = dict.fromkeys(t[:5] for t in tiles[:6])
    for bm, bk, gm in (
        (32, 128, 16),
        (48, 128, 16),
        (64, 64, 16),
        (64, 128, 16),
        (64, 64, 32),
        (64, 128, 32),
        (96, 64, 32),
        (128, 64, 32),
        (128, 64, 64),
        (192, 128, 48),
    ):
        shapes[bm, 64 if gate else 128, bk, gm, 16 if gate else 32] = None
    for bm, bn, bk, gm, gn in shapes:
        if bk < 64 or bm == gm:
            continue
        for mapping in maps(bm // gm, bn // gn):
            for flags in (
                4612 | (71 if gate else 68) << 47,
                4612 | (16 << 47) | (5 << 30),
            ):
                cfg = (
                    bm,
                    bn,
                    bk,
                    gm,
                    gn,
                    flags | (0 if gate else 256),
                    1 | (mapping << 58),
                )
                if valid(gate, n, k, cfg):
                    yield cfg
