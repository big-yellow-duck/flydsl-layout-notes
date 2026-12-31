"""Explore independent wave grouping of ordered GEMVs and hybrid tiles."""

import sys
from dataclasses import asdict
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab1100.rdna_linear.row_dot import RowDotConfig
from lab1151.paired_study.waves import prepare
from nominate import PAIRS, F, write


def options(shape):
    m, n, *_ = shape
    mix = m > 1 and n > 9000
    rng = Random(188076 + m * 91 + n)
    result = []
    for i in range(16):
        waves = (1, 2, 4, 8)[i % 4] if mix else (2, 4, 8, 4)[i % 4]
        unroll = (2, 4, 8, 4)[i // 4]
        pack = (i + i // 4) % 2
        dot = RowDotConfig(
            cols=1 if i < 12 or mix else 2,
            unroll=unroll,
            cache=6 if mix else (0, 1, 3, 6)[(i + i // 4) % 4],
            hot=0 if mix else rng.choice((0, 0, 1)),
            reduction=4,
        )
        cfg = {
            "kernel": "ordered_waves",
            "waves": waves,
            "dot": asdict(dot),
            "cache": rng.choice((0, 1, 3, 6)) if mix else 0,
            "pack": pack if mix else 0,
            "unroll": unroll if mix else 1,
        }
        spec = {"config": cfg, "order": rng.randrange(2)}
        prepare(shape, spec)
        if spec not in result:
            result.append(spec)
    return result


if __name__ == "__main__":
    plans = {}
    for groups in PAIRS.values():
        for n, aux in groups:
            for m in range(1, 6):
                shape = m, n, aux, 2048, 2112, 2112
                plans["gfx1151/" + "/".join(map(str, shape))] = options(shape)
    write(F / "waves.json", plans)
