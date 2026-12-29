"""Keep all FP8 K groups in LDS for one or more groups of down columns."""

from common import RESULTS, SHAPES
from rank import projections


def layouts(shape, gate, tiles):
    if gate:
        return
    h, k = shape[:2]
    for bm, gm in (
        (16, 16),
        (32, 16),
        (32, 32),
        (48, 16),
        (48, 48),
        (64, 16),
        (64, 32),
        (80, 16),
        (96, 32),
    ):
        for bn, gn in ((64, 16), (64, 32), (128, 16), (128, 32), (256, 32)):
            waves = (bm // gm) * (bn // gn)
            if not 4 <= waves <= 16 or h % bn:
                continue
            for bk in (64, 128):
                if k % bk:
                    continue
                for mode in (
                    1,
                    2,
                    3,
                    4,
                    5,
                    7,
                    9,
                    11,
                    13,
                    17,
                    19,
                    33,
                    35,
                    37,
                    39,
                    41,
                    45,
                    59,
                ):
                    blocks = 1 << (mode // 2 % 4)
                    if h % (bn * blocks):
                        continue
                    if mode & 16 and k > 768:
                        continue
                    if bm == 16 and mode not in (1, 5, 9, 13, 33, 45):
                        continue
                    if mode & 1 == 0 and bm // gm == 1:
                        continue
                    if gm == 48 and mode not in (1, 3, 9, 33):
                        continue
                    for packed, masked, policy in ((0, 256, 5), (0, 0, 0), (1, 256, 5)):
                        if (packed or not masked) and mode not in (
                            1,
                            3,
                            5,
                            9,
                            11,
                            33,
                            41,
                        ):
                            continue
                        if packed and bm // gm > 3:
                            continue
                        mem = bm * (k + 4) + bn * (bk >> packed)
                        if mem > 65536:
                            continue
                        f = 4612 | masked | packed | (policy << 30) | (policy << 33)
                        yield bm, bn, bk, gm, gn, f, 1 | (mode << 64)


def options(table, model, m):
    g, d, direct, post = table[model, m][1]
    if direct or g[0] < 16:
        return
    if len(g) == 7 and (g[5] & (2047 << 36) or g[6] & (1 << 31)):
        return
    ranks = projections([RESULTS / "hold.jsonl"])
    order = ranks[model, m, "down"]
    fused = [cfg for cfg in order if cfg[6] >> 64 & 1]
    separate = [cfg for cfg in order if not cfg[6] >> 64 & 1]
    size = SHAPES[model][0]
    windows = (d[5] >> 21 & 63 or 1) if len(d) == 7 else 1
    for cfg in (*fused[:10], *separate[:4]):
        yield g, cfg, False, post
        grouped = cfg[1] << (cfg[6] >> 65 & 3)
        for parts in dict.fromkeys((windows, 1)):
            if size % (grouped * parts):
                continue
            flag = cfg[5] | ((parts if parts > 1 else 0) << 21)
            if parts > 1:
                yield g, (*cfg[:5], flag, cfg[6]), False, post
            yield g, (*cfg[:5], flag | 131072, cfg[6]), False, post
