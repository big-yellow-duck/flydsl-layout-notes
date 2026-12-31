"""gFX1151 cache experiments for Qwen4 and TP-local skinny products.

Screen partitioned weights under the real loaded stride. Test opposing
activation/weight cache policies only on M where read and hot behavior differ.
"""

from prepare import shapes, dump


def striped(m, n, k):
    for w in (2, 4, 8, 16):
        if k % (256 * w):
            continue
        for cols in (1, 2, 4):
            if n % cols or m * cols > 12 or k * cols // w * m > 16384:
                continue
            if n <= 640 and (cols > 1 and w < 8 or cols > 2):
                continue
            if cols == 4 and w > 4:
                continue
            chunks = k * cols // (256 * w)
            for r, par in [(0, 1), (1, 1), (0, 0)]:
                if not par and m == 1:
                    continue
                for hot, hc in [
                    (0, 0),
                    (1, 0),
                    (1, 3),
                    (chunks // 2, 3),
                    (-2, 3),
                    (-4, 0),
                    (-8, 3),
                ]:
                    if hot == 0 and hc:
                        continue
                    if r and hot < 0 and n > 2048:
                        continue
                    if not par and hot < 0:
                        continue
                    if hot == chunks and hc == 0 and not r:
                        continue
                    yield dict(
                        kernel="stripe",
                        cols=cols,
                        waves=w,
                        cache=6,
                        chains=1,
                        hot=hot,
                        hot_cache=hc,
                        store_cache=0,
                        rotate=r,
                        parallel=par,
                    )
                if m <= 4 and w in (4, 8):
                    for cc in (0, 3):
                        yield dict(
                            kernel="stripe",
                            cols=cols,
                            waves=w,
                            cache=6,
                            chains=2,
                            hot=1,
                            hot_cache=0,
                            store_cache=cc,
                            rotate=r,
                            parallel=par,
                        )


def mixed(m, n, k):
    if n <= 640:
        return
    for w, u, j in [(1, 4, 1), (1, 2, 2), (4, 2, 1), (4, 4, 2), (2, 4, 1), (2, 1, 2)]:
        if n % (j * w) or k % (u * 256) or m * j * u > 32:
            continue
        for hot, hc, r in [(1, 0, 0), (1, 0, 1), (1, 3, 0), (u * j // 2, 3, 1)]:
            yield dict(
                kernel="mixed",
                cols=j,
                waves=w,
                unroll=u,
                chains=1,
                rotate=r,
                hot=hot,
                hot_cache=hc,
            )


def main():
    grid = {}
    for sid, ms in [
        (109, (1, 2)),
        (110, (1, 2)),
        (24, range(1, 9)),
        (115, range(1, 6)),
        (116, range(1, 6)),
        (117, range(1, 9)),
        (155, range(1, 9)),
        (120, (1,)),
        (154, range(1, 6)),
        (119, (1, 2, 3)),
        (118, (1, 2, 3)),
        (4, (1,)),
    ]:
        n, k = [int(shapes[sid][t]) for t in ("n", "k")]
        stride = k + (64 if k % 1024 == 0 else 0)
        for m in ms:
            entries = {}
            for v in (*striped(m, n, k), *mixed(m, n, k)):
                entries[tuple(v.items())] = v
            pool = list(entries.values())
            if sid == 4:
                pool = pool[::4]
            if pool:
                grid[f"gfx1151/{m}/{n}/{k}/{stride}"] = pool
    dump("stripe_grid", grid)
    dump(
        "stripe_sample",
        {
            k: v[:: max(1, len(v) // 16)]
            for k, v in grid.items()
            if k
            in (
                "gfx1151/1/12288/2048/2112",
                "gfx1151/4/2048/4096/4160",
                "gfx1151/5/272/8192/8256",
            )
        },
    )


if __name__ == "__main__":
    main()
