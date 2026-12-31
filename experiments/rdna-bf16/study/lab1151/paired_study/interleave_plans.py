"""Deterministic neighboring and aligned K offsets for grouped wave trials."""

import sys
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab1151.paired_study.interleave import prepare
from nominate import PAIRS, F, write


def candidates(shape):
    m, n, *_ = shape
    rng = Random(900511 + 41 * n + m)
    specs = []
    for i in range(12):
        waves = (2, 4, 8)[i % 3]
        groups = n // (16 * waves)
        valid = [x for x in (16, 8, 4, 2) if groups % x == 0]
        gap = (valid[0], groups, valid[1], valid[0])[i // 3]
        order = rng.randrange(2)
        config = {
            "kernel": "interleaved_waves",
            "waves": waves,
            "gap": gap,
            "unroll": (4, 8, 2, 4)[i // 3],
            "pack": int(i // 3 in (0, 2)),
            "cache": rng.choice((0, 1, 3, 6)),
        }
        spec = {"config": config, "order": order}
        prepare(shape, spec)
        indices = [
            g // gap * (gap * waves) + gap * w + g % gap
            for g in range(groups)
            for w in range(waves)
        ]
        assert sorted(indices) == list(range(n // 16))
        specs.append(spec)
    return specs


if __name__ == "__main__":
    plans = {}
    for group in PAIRS.values():
        for n, b in group:
            for m in (2, 3, 4, 5, 6, 7, 8, 16):
                if n < 9000 and m < 6:
                    continue
                shape = m, n, b, 2048, 2112, 2112
                plans["gfx1151/" + "/".join(map(str, shape))] = candidates(shape)
    write(F / "interleave.json", plans)
