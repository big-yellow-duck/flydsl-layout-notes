"""Generate practical rectangular-panel WMMA schedules for the compute-bound cases."""

from prepare import shapes, dump


def make(bm, bn, bk, wm, wn, stages, gm, gn, order, a=0, b=0, c=3, rotate=0):
    return dict(
        kernel="panel",
        group_tile_m=bm,
        group_tile_n=bn,
        stage_k=bk,
        waves_m=wm,
        waves_n=wn,
        stages=stages,
        group_m=gm,
        group_n=gn,
        pad=-1,
        right_cache_modifier=b,
        left_cache_modifier=a,
        schedule=order,
        store_cache=c,
        rotate=rotate,
    )


def candidates(m, n, k):
    for geom in [
        (128, 128, 32, 2, 2, 1),
        (128, 128, 64, 4, 2, 2),
        (128, 128, 64, 2, 4, 2),
        (128, 128, 32, 2, 2, 2),
        (64, 128, 64, 2, 2, 2),
        (128, 64, 64, 2, 2, 2),
        (256, 64, 64, 4, 2, 1),
        (64, 256, 64, 2, 4, 1),
    ]:
        bm, bn, bk, wm, wn, stages = geom
        if m < bm or n < bn or k % (bk * stages):
            continue
        if m < 256 and bm >= 128 and n < 4096:
            continue
        tests = [
            (8, 8, 1, 0, 0, 3),
            (-8, 8, 1, 0, 0, 3),
            (-8, -8, 1, 0, 1, 3),
            (4, 16, 1, 0, 1, 3),
            (4, -32, 1, 0, 0, 3),
            (8, -16, 3, 0, 0, 0),
            (8, -8, 4, 0, 1, 3),
            (8, -8, 1, 0, 0, 6),
        ]
        if bm == bn and ((wm, wn) == (4, 2) or stages == 1):
            tests.extend(
                [
                    (2, 4, 1, 0, 0, 0),
                    (-4, 4, 1, 0, 6, 3),
                    (-4, -4, 1, 0, 1, 3),
                    (4, 4, 1, 0, 0, 3),
                    (-8, 16, 3, 0, 0, 3),
                    (-4, 16, 1, 0, 0, 3),
                    (8, 32, 3, 1, 0, 3),
                    (16, -8, 1, 1, 0, 3),
                    (-16, 8, 1, 0, 0, 3),
                    (8, 8, 1, 0, 1, 0),
                    (8, 8, 1, 0, 0, 1),
                    (8, 8, 1, 1, 1, 3),
                    (-8, 32, 1, 6, 0, 3),
                    (2, 64, 1, 6, 0, 3),
                    (16, 8, 1, 1, 6, 3),
                    (8, 4, 4, 0, 0, 3),
                    (16, 8, 3, 0, 0, 3),
                    (4, 16, 1, 0, 6, 0),
                ]
            )
        for config in tests:
            yield make(*geom, *config)


def plan():
    data = {}
    sample = {}
    for sid in [109, 24, 110, 112, 117, 155, 120, 126, 141, 32]:
        n, k = (int(shapes[sid][v]) for v in ("n", "k"))
        s = k + 64 if k % 1024 == 0 else k
        for m in [256, 512, 2048, 8192]:
            key = f"gfx1151/{m}/{n}/{k}/{s}"
            pool = list(candidates(m, n, k))
            if not pool:
                continue
            data[key] = pool
            if sid == 109 and m == 512:
                sample[key] = pool[:9] + pool[26:36]
            if sid == 126 and m == 256:
                sample[key] = pool[:9]
    dump("panel_search", data)
    dump("panel_sample", sample)


if __name__ == "__main__":
    plan()
