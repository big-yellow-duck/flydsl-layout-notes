"""Stage a wider K panel and issue just the valid K16 groups in the tail."""

from common import RESULTS, SHAPES
from extensions import OUTPUT
from panels import valid
from rank import projections


def layouts(shape, gate, tiles):
    h, i = shape[:2]
    if gate or i % 256 == 0:
        return
    for bm, gm in (
        (16, 16),
        (32, 16),
        (48, 16),
        (64, 16),
        (32, 32),
        (64, 32),
        (96, 32),
        (128, 32),
        (96, 48),
        (64, 64),
        (128, 64),
    ):
        for bn in (64, 128, 256):
            for gn in (16, 32):
                for bk in (128, 256):
                    if not i % bk:
                        continue
                    for mode, policy in ((4, 0), (76, 0), (80, 5), (84, 1), (12, 5)):
                        f = 4612 | (mode << 47) | (policy << 30)
                        if mode & 8:
                            f |= 256
                        cfg = bm, bn, bk, gm, gn, f, 1
                        if valid(gate, h, i + (-i % bk), cfg):
                            yield cfg


def options(table, model, m):
    g, d, _, post = table[model, m][1]
    candidates = projections([RESULTS / "ragged.jsonl"])
    options = candidates.get((model, m, "down"), [])
    output = 0 if len(d) != 7 else d[5] & OUTPUT
    windows = output >> 21 or 1
    h = SHAPES[model][0]
    for cfg in options[:12]:
        yield g, cfg, False, post
        if output and h % (windows * cfg[1]) == 0:
            yield g, (*cfg[:5], cfg[5] | output, 1), False, post
        if not output and cfg in options[:6]:
            yield g, (*cfg[:5], cfg[5] | (1 << 17), 1), False, post
