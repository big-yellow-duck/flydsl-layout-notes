"""Explore 16-wave WMMA and cross-wave operand reuse in large dense prefill."""

from prepare import shapes, dump


def candidates(m, n, k):
    for bm, bn, bk, wm, wn in (
        (256, 256, 32, 4, 4),
        (256, 128, 64, 4, 4),
        (128, 256, 64, 4, 4),
        (256, 128, 32, 4, 4),
        (128, 256, 32, 4, 4),
        (256, 64, 64, 8, 2),
        (64, 256, 64, 2, 8),
        (128, 128, 64, 4, 4),
    ):
        if n < bn or m < bm or k % bk:
            continue
        for stages in (2, 1):
            if (bm + bn) * stages * bk > 32768 or k % (stages * bk):
                continue
            for gm, b, order in [
                (-8, 1, 1),
                (8, 0, 1),
                (-16, 0, 0),
                (4, 6, 1),
                (16, 0, 3),
                (8, 1, 2),
            ]:
                if stages == 1 and bk == 32 and order in (2, 3):
                    continue
                yield dict(
                    kernel="prefetch",
                    group_tile_m=bm,
                    group_tile_n=bn,
                    stage_k=bk,
                    waves_m=wm,
                    waves_n=wn,
                    group_m=gm,
                    pad=-1,
                    right_cache_modifier=b,
                    stages=stages,
                    schedule=order,
                )


if __name__ == "__main__":
    data = {}
    for sid in (109, 110, 24, 120, 126, 141, 32):
        n, k = (int(shapes[sid][v]) for v in ("n", "k"))
        s = k + 64 if not k % 1024 else k
        for m in (512, 1856, 2048, 6336, 8192):
            data[f"gfx1151/{m}/{n}/{k}/{s}"] = list(candidates(m, n, k))
    dump("macro_search", data)
