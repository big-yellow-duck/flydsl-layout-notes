"""Sweep the cross-wave WMMA reduction with separate activation and weight policies."""

from plans import dump
from prepare import shapes


def candidates(sid, m, n, k):
    skinny = n < 512
    for bm, bn in (
        (16, 16),
        (32, 16),
        (64, 16),
        (16, 32),
        (32, 32),
        (64, 32),
        (16, 64),
        (32, 64),
        (64, 64),
    ):
        if bm > m or bn > n or k % 128:
            continue
        if n > 1024 and bm * bn < 1024:
            continue
        for waves in (2, 4, 8, 16):
            if bm * bn * waves * 4 > 65536:
                continue
            if waves == 16 and m >= 512:
                continue
            if waves >= 8 and m >= 1024 and not skinny:
                continue
            for bk in (128, 256, 512):
                if bk % (waves * 16) or k % bk or (bm + bn) * bk // waves > 8192:
                    continue
                if bm * bn * (bk // 16 // waves) > 32768:
                    continue
                if bk == 512 and (waves < 8 or m >= 512):
                    continue
                for transpose, act, wcache, mode, shift, cc in [
                    (0, 0, 0, 1, 0, 3),
                    (1, 0, 0, 0, 0, 3),
                    (1, 6, 0, 1, 1, 0),
                    (0, 0, 6, 0, 1, 0),
                ]:
                    if n >= 1024 and (transpose == 1 or cc == 0) and bk != 256:
                        continue
                    if not skinny and act == 6:
                        continue
                    yield dict(
                        kernel="spread",
                        group_tile_m=bm,
                        group_tile_n=bn,
                        stage_k=bk,
                        waves_k=waves,
                        right_cache_modifier=wcache,
                        contiguous=mode,
                        store_cache=cc,
                        left_cache_modifier=act,
                        transpose=transpose,
                        shift=shift,
                    )


def plan():
    cases, pilot = {}, {}
    for sid in [115, 114, 155, 116, 24, 117, 109, 110, 120, 122, 137, 112, 111, 93]:
        n, k = (int(shapes[sid][v]) for v in ("n", "k"))
        s = k + 64 if k % 1024 == 0 else k
        ms = (
            (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
            if n < 512
            else (16, 32, 64, 128, 256, 512)
            if n <= 2048
            else (16, 32, 64, 128)
        )
        for m in ms:
            key = f"gfx1151/{m}/{n}/{k}/{s}"
            pool = list(candidates(sid, m, n, k))
            if pool:
                cases[key] = pool
            if (sid, m) in ((155, 128), (115, 512), (24, 128), (109, 32)):
                pilot[key] = pool[:: max(1, len(pool) // 8)]
    dump("spread_grid", cases)
    dump("spread_sample", pilot)


if __name__ == "__main__":
    plan()
