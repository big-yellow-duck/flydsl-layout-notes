from kernel import Config


def current(m, n, k):
    """Extend the Qwen3 head defaults to other contiguous K dimensions."""
    if m <= 16:
        bm, bn, bk, wm, wn, cache = 16, 32, 512, 1, 2, 1
    elif m <= 64:
        bm, bn, bk, wm, wn, cache = 32, 32, 256, 1, 2, 5
    elif m <= 128:
        bm, bn, bk, wm, wn, cache = 128, 64, 128, 2, 2, 5
    elif m <= 256:
        bm, bn, bk, wm, wn, cache = 128, 64, 64, 2, 2, 5
    else:
        bm, bn, bk, wm, wn, cache = 128, 128, 32, 2, 2, 5 if m == 512 or n % 128 else 0
    while bk > 32 and k % bk:
        bk //= 2
    return Config(bm, bn, bk, cache, 0, 8, wm, wn, 8 if m <= 256 else 4)


def challenger(m, n, k):
    if m <= 32:
        if n <= 32768 or k % 512:
            bm, bn, bk, wm, wn, cache = 16 if m <= 16 else 32, 16, 256, 1, 1, 1
        elif m <= 16:
            bm, bn, bk, wm, wn, cache = 16, 32, 512, 1, 2, 3
        else:
            bm, bn, bk, wm, wn, cache = 32, 64, 256, 1, 4, 5
    elif m <= 128:
        bm, bn, bk, wm, wn, cache = 64, 64, 128, 2, 2, 5
    elif m <= 256:
        bm, bn, bk, wm, wn, cache = 64, 64, 64, 1, 2, 5
    elif n % 128 or m == 512:
        bm, bn, bk, wm, wn, cache = 128, 64, 64, 2, 2, 5
    else:
        bm, bn, bk, wm, wn, cache = 128, 128, 64, 4, 2, 5
    while bk > 32 and k % bk:
        bk //= 2
    if bk == 32 and wm * wn > 4:
        bm, bn, bk, wm, wn, cache = 128, 64, 32, 2, 2, 0
    return Config(bm, bn, bk, cache, 0, 8, wm, wn, 8 if m <= 256 else 4)
