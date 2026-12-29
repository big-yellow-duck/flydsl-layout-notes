"""Expand a wave's K64 loop and compare the final partial step independently."""

from common import RESULTS, SHAPES
from rank import projections
from tune import rows


def leaders(shape, gate):
    name = next(n for n, dims in SHAPES.items() if dims == shape)
    tag = "gate" if gate else "down"
    ranks = projections([RESULTS / "adaptive.jsonl", RESULTS / "stripes.jsonl"])
    seen = {}
    for m in (128, 256, 512, 1024):
        for cfg in ranks[name, m, tag][:3]:
            seen[cfg] = None
    for bm, split in ((16, 8), (16, 4), (32, 4), (32, 2), (48, 2), (64, 2)):
        m = min(512, 8 * bm)
        m = 1 << (m.bit_length() - 1)
        for cfg in ranks[name, m, tag]:
            if cfg[0] == bm and cfg[3] == split:
                seen[cfg] = None
                break
    for r in rows(RESULTS / "fourteenth.jsonl"):
        if r.get("model") == name:
            cfg = tuple(r["selector"][not gate])
            if len(cfg) == 4 and cfg[0] >= 16 and cfg[1] >= 100:
                seen[cfg] = None
    return seen


def layouts(shape, gate, tiles):
    depth = shape[not gate] // 64
    for bm, key, _, split in leaders(shape, gate):
        flags, mode = divmod(key - 100, 4)
        parts = (depth + split - 1) // split
        # Keeping the instruction footprint small matters on wide gates.
        for unroll in (0, 1, 2, 3):
            if unroll == 3 and (parts <= 3 or parts * bm * (1 + gate) > 448):
                continue
            if unroll == 2 and parts < 3:
                continue
            for pair in (0, 1):
                if not (pair or unroll):
                    continue
                mask = flags | (unroll << 14) | (pair << 16)
                yield bm, 100 + mode + mask * 4, False, split
                if pair and unroll <= 1:
                    yield bm, 100 + mode + (mask ^ 2) * 4, False, split
        if bm > 32 or split < 2:
            continue
        for count in (3, 5, 6, 8, 10, 11, 12):
            # Non-power-of-two splits use a full wave to sum all the rows.
            if (
                count == split
                or depth % count
                or count > depth
                or (bm * (1 + gate) * count > 768)
            ):
                continue
            for unroll in (0, 1):
                mask = (flags & ~4) | (unroll << 14)
                yield bm, 100 + mode + mask * 4, False, count
