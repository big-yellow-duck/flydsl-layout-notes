"""Find the transition between local reduction and an FP32 partial workspace."""

from plans import dump
from prepare import shapes
from itertools import product


def global_split(m, n, k):
    for bm, bn, bk, wm, wn in [
        (16, 16, 64, 1, 1),
        (16, 16, 128, 1, 1),
        (16, 32, 128, 1, 2),
        (16, 64, 128, 1, 2),
        (32, 16, 128, 2, 1),
        (32, 32, 64, 1, 1),
        (32, 32, 128, 2, 2),
        (32, 64, 128, 2, 2),
        (64, 32, 128, 2, 2),
        (64, 64, 64, 2, 2),
        (64, 64, 128, 2, 2),
        (128, 64, 64, 2, 2),
        (64, 128, 64, 2, 2),
    ]:
        if bm > max(16, m) or bn > n or m >= 128 and bm < 32:
            continue
        if m >= 512 and bm < 64 and n >= 256:
            continue
        if bm * bn < 1024 and n > 1024:
            continue
        tiles = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
        for parts in (2, 4, 8, 16, 32):
            if k % (parts * bk) or (max(16, m) * parts * n > 2**22):
                continue
            waves = tiles * parts * wm * wn
            if waves > 1408 or tiles * parts > 704 or waves < 40 and parts < 32:
                continue
            for order, rot, direct, ac, bc, w, t, cc in [
                (0, 0, 0, 0, 0, 4, 128, 0),
                (1, 1, 0, 0, 3, 4, 128, 3),
                (1, 3, 0, 0, 6, 4, 64, 0),
                (1, 1, 1 if n > 128 else 2, 3, 0, 4, 128, 0),
                (0, 3, 3, 0, 0, 2, 64, 3),
            ]:
                if direct and (tiles * parts > 320 or bm > 64 or bn > 64):
                    continue
                if direct == 3 and (wm * wn > 2 or bm > 32):
                    continue
                yield dict(
                    kernel="split_k",
                    group_tile_m=bm,
                    group_tile_n=bn,
                    stage_k=bk,
                    waves_m=wm,
                    waves_n=wn,
                    stages=1,
                    group_m=8,
                    pad=-1,
                    parts=parts,
                    reduction_threads=t,
                    reduction_width=w,
                    schedule=order,
                    direct=direct,
                    rotate=rot,
                    right_cache_modifier=bc,
                    left_cache_modifier=ac,
                    store_cache=cc,
                )


def cyclic(m, n, k):
    if n % 16 or k % 256:
        return
    for bm, bn, bk, w in [
        (16, 32, 256, 4),
        (16, 64, 256, 4),
        (16, 64, 256, 8),
        (32, 32, 256, 4),
        (32, 64, 256, 4),
        (32, 64, 256, 8),
        (64, 32, 256, 4),
        (64, 64, 256, 4),
        (64, 64, 128, 2),
        (32, 32, 128, 4),
        (16, 16, 256, 4),
        (16, 32, 128, 4),
    ]:
        if bm > m or bn > n or (m >= 64 and bm < 32 and n > 1024):
            continue
        for trans, cont, b_cache, cc in [
            (0, 1, 0, 3),
            (0, 0, 0, 0),
            (1, 1, 0, 3),
            (1, 0, 6, 3),
            (0, 1, 6, 0),
        ]:
            yield dict(
                kernel="spread",
                group_tile_m=bm,
                group_tile_n=bn,
                stage_k=bk,
                waves_k=w,
                left_cache_modifier=0,
                right_cache_modifier=b_cache,
                store_cache=cc,
                shift=3,
                transpose=trans,
                contiguous=cont,
            )


def main():
    plan = {}
    sample = {}
    for sid in [
        115,
        114,
        155,
        154,
        116,
        117,
        118,
        24,
        109,
        110,
        120,
        112,
        122,
        137,
        119,
    ]:
        n, k = (int(shapes[sid][col]) for col in ("n", "k"))
        s = k + (64 if k % 1024 == 0 else 0)
        ms = (16, 32, 64, 128)
        if n <= 1024:
            ms += (256, 512, 1024, 2048)
        if n <= 272:
            ms += (4, 6, 8)
        for m in ms:
            key = f"gfx1151/{m}/{n}/{k}/{s}"
            opts = list(global_split(m, n, k)) if n <= 2048 else []
            if sid in (115, 155, 24) and m == 64 and opts:
                sample[key] = opts[:: max(1, len(opts) // 12)]
            if m <= 256:
                opts.extend(cyclic(m, n, k))
            if opts:
                plan[key] = opts
    dump("cross_grid", plan)
    dump("cross_sample", sample)


if __name__ == "__main__":
    main()
