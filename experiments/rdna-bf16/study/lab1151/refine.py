"""Target the underfilled K and N dimensions seen in projected Qwen4 / Inkling work."""

from plans import dump
from configs import describe, valid, tiled
from common import shape, SHAPES


def packs(sid, m, n, k):
    if k % 256 or m > 8:
        return
    big = SHAPES[sid]["kind"] == "head"
    for w in [2, 3, 4, 6, 8, 9, 16]:
        if k % (256 * w) or (big and w == 2):
            continue
        # Inkling K=2304 and 4608 require non-power-of-two reductions.
        for h in [6, 0] if n < 4096 else [6]:
            if w in (3, 6, 9):
                yield describe(
                    "split_dot", rows=m, waves=w, cache=h, chains=2, fixed_k=1
                )
            if w >= 4 and k // (256 * w) <= 8:
                for chain, contig in [(1, 0), (4, 0), (2, 1)]:
                    yield describe(
                        "split_dot",
                        rows=m,
                        waves=w,
                        cache=h,
                        chains=chain,
                        fixed_k=1,
                        contiguous=contig,
                    )
            for cols in [1, 2, 4]:
                if cols * m > 16:
                    continue
                # Keep the launch viable for low-N reductions.
                if n // cols * w < 128:
                    continue
                for chains, rotate, fold in [
                    (1, 0, 1),
                    (2, 0, 0),
                    (2, 1, 1),
                    (4, 0, 1),
                ]:
                    if (fold and w & (w - 1)) or (w >= 8 and cols == 4 and m >= 4):
                        continue
                    if big and rotate:
                        continue
                    if m * cols * chains > 48:
                        continue
                    yield describe(
                        "packed",
                        waves=w,
                        cols=cols,
                        chains=chains,
                        cache=h,
                        rotate=rotate,
                        fold=fold,
                        fixed_k=1,
                    )
    if m <= 4 and k // 256 <= 64:
        # Non-LDS path for N large enough to saturate a wave per dot product.
        for j in [1, 2, 4]:
            for d in [1, 2]:
                yield describe(
                    "packed",
                    waves=1,
                    cols=j,
                    chains=d,
                    cache=6,
                    fold=0,
                    fixed_k=int(k <= 4096),
                )


def skinny(sid, m, n, k):
    if n > 1024 or m < 16:
        return
    for bm, bn, wm, wn in (
        (16, 16, 1, 1),
        (32, 16, 1, 1),
        (32, 16, 2, 1),
        (64, 16, 2, 1),
        (64, 32, 2, 1),
        (64, 32, 2, 2),
        (128, 32, 4, 1),
        (64, 64, 2, 2),
        (128, 64, 4, 1),
        (128, 64, 4, 2),
        (128, 64, 2, 2),
        (128, 16, 4, 1),
        (128, 32, 2, 1),
        (32, 32, 1, 1),
        (32, 64, 1, 2),
    ):
        if bm > m or bn > n:
            continue
        for bk in (64, 128):
            if k % bk:
                continue
            for h, gm, stages, order in [
                (0, 4, 1, 1),
                (1, 8, 2, 1),
                (6, -4, 1, 1),
                (0, -4, 2, 2),
            ]:
                yield tiled(bm, bn, bk, wm, wn, h, gm, -1, stages, order)
            if bn <= 32 and bm >= 64:
                for h, d in [(0, 2), (6, 2)]:
                    yield describe(
                        "stream",
                        group_tile_m=bm,
                        group_tile_n=bn,
                        stage_k=bk,
                        waves_m=wm,
                        waves_n=wn,
                        right_cache_modifier=h,
                        group_m=8,
                        pad=-1,
                        direct=d,
                        rotate=1,
                        schedule=1,
                    )
    if m <= 256:
        for bm, bn in [(16, 16), (32, 16), (16, 32), (32, 32)]:
            if n % bn or bm > m:
                continue
            for w in [2, 4, 8, 16]:
                if (bm + bn) * 256 // w > 8192:
                    continue
                for h, mode in [(0, 0), (6, 0), (0, 1)]:
                    yield describe(
                        "local_k",
                        group_tile_m=bm,
                        group_tile_n=bn,
                        stage_k=256,
                        waves_k=w,
                        right_cache_modifier=h,
                        contiguous=mode,
                    )


def plan(fn, ids, ms):
    data = {}
    for sid in ids:
        n, k = shape(sid)
        s = k + 64 if k % 1024 == 0 else k
        for m in ms:
            pool = []
            for spec in fn(sid, m, n, k):
                if not valid(spec, m, n, k) or spec in pool:
                    continue
                pool.append(spec)
            if pool:
                data[f"gfx1151/{m}/{n}/{k}/{s}"] = pool
    dump(fn.__name__ + "_search", data)


if __name__ == "__main__":
    plan(
        packs,
        [
            109,
            24,
            110,
            115,
            116,
            117,
            112,
            154,
            155,
            120,
            126,
            125,
            128,
            4,
            5,
            119,
            141,
        ],
        [1, 2, 4, 8],
    )
    plan(
        skinny, [115, 114, 155, 154, 116, 117], [16, 32, 64, 128, 256, 512, 2048, 8192]
    )
