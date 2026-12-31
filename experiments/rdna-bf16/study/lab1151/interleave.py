"""Place operand prefetch or LDS publication inside the WMMA schedule."""

from panels import make
from prepare import shapes, dump


def schedules(m, n, k):
    tiles = [
        (128, 128, 32, 2, 2, 1),
        (128, 128, 64, 4, 2, 2),
        (128, 128, 64, 2, 4, 2),
        (128, 128, 64, 4, 2, 1),
        (128, 128, 32, 2, 2, 2),
        (128, 64, 64, 2, 2, 2),
        (64, 128, 64, 2, 2, 2),
        (64, 256, 64, 2, 4, 1),
        (256, 64, 64, 4, 2, 1),
    ]
    for bm, bn, bk, wm, wn, stages in tiles:
        if bm > m or bn > n or k % (bk * stages):
            continue
        for schedule in range(5, 11):
            if schedule == 10 and (stages == 1 or bk == 32):
                continue
            for gm, gn, bc, shift in [(4, 16, 0, 0), (-8, 8, 1, 0), (8, 8, 0, 1)]:
                if shift and schedule in (6, 7, 9):
                    continue
                if shift and (m > 2048 or bm != bn):
                    continue
                d = make(bm, bn, bk, wm, wn, stages, gm, gn, schedule, 0, bc, 3, shift)
                d.update(kernel="pipeline")
                yield d


def main():
    grid = {}
    pilot = {}
    for sid in [24, 109, 110, 120, 117, 155, 112, 126, 141, 93, 32]:
        n, k = [int(shapes[sid][t]) for t in ("n", "k")]
        s = k + 64 if k % 1024 == 0 else k
        for m in (128, 256, 512, 1024, 2048, 4096, 8192):
            key = f"gfx1151/{m}/{n}/{k}/{s}"
            full = list(schedules(m, n, k))
            if m == 512 and sid == 110:
                pilot[key] = [
                    spec
                    for spec in full
                    if spec["group_m"] == 4
                    and spec["group_tile_n"] == spec["group_tile_m"] == 128
                    and spec["waves_m"] == 4
                ]
            if m == 512 and sid == 155:
                pilot[key] = [
                    spec
                    for spec in full
                    if spec["group_m"] == 4
                    and spec["group_tile_n"] == spec["group_tile_m"] == 128
                    and spec["waves_m"] == 2
                    and spec["stage_k"] == 32
                ]
            if m > 2048 or sid in (112, 126, 141, 93, 32):
                full = full[::3]
            if full:
                grid[key] = full
    dump("pipe_pilot", pilot)
    dump("pipe_grid", grid)


if __name__ == "__main__":
    main()
