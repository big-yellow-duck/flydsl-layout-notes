"""Keep masked BF16 buffer stores and disable only the gfx1201 store hints."""


def default_writes(tile):
    if len(tile) != 7:
        return tile
    return *tile[:6], tile[6] & ~(7 << 44)


def options(table, model, m):
    targets = {
        ("Qwen4", 1024),
        ("Qwen3", 512),
        ("Qwen3.8", 2048),
        ("Inkling", 256),
        ("Gemma4", 512),
    }
    if (model, m) not in targets:
        return
    g, d, direct, post = table[model, m][1]
    left = default_writes(g)
    right = default_writes(d)
    assert (g, d) != (left, right)
    yield left, right, direct, post
    yield g, right, direct, post
    yield left, d, direct, post
