"""Construct the separate K16 schedules omitted by the shared-order screen."""

import json
import sys
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab1151.paired_study.split_order import geometry, prepare
from nominate import PAIRS, F, write
from upper import tile_signature


def candidates(shape, records, limit=20):
    m, n, b, *_ = shape
    layout = geometry(m, n, b)
    for (axis, width), r in zip(layout, records, strict=True):
        tiles = tile_signature(r)
        assert tiles and all(
            start == ((i if axis == 1 else j) * 16 // width * 8) % 128
            for i, row in enumerate(tiles)
            for j, start in enumerate(row)
        )
    rng = Random(715991 + m * 831 + n)
    values = []
    for iteration in range(1500):
        waves = rng.choice((1, 2, 2, 4, 4))
        bn = layout[0][1]
        bm = rng.choice(
            [v for v in (16, 32, 48, 64, 96, 128) if v <= (64 if m <= 64 else 128)]
        )
        feasible = [
            (wm, waves // wm)
            for wm in (1, 2, 4)
            if waves % wm == 0
            and bm % (16 * wm) == 0
            and bn % (16 * (waves // wm)) == 0
            and bm * bn <= 256 * waves * 10
        ]
        if not feasible:
            continue
        wm, wn = rng.choice(feasible)
        code = {
            "bm": bm,
            "bn": bn,
            "bk": rng.choice((32, 64, 64, 128)),
            "wm": wm,
            "wn": wn,
            "group": rng.choice((1, 2, 4, 8)),
            "direct": rng.choice((0, 0, 1, 3, 3)),
            "cache": rng.choice((0, 1, 3, 6)),
            "schedule": rng.choice((0, 1, 2, 3, 4, 5)),
            "stages": rng.choice((1, 1, 1, 2)),
        }
        aux = {"cache": rng.choice((0, 1, 3, 6)), "unroll": rng.choice((1, 2, 2, 4))}
        cfg = {"kernel": "staggered_pair", "main": code, "aux": aux}
        spec = {"config": cfg, "order": iteration % 2}
        try:
            prepare(shape, spec)
        except ValueError:
            continue
        if spec not in values:
            values.append(spec)
        if len(values) == limit:
            break
    return values


if __name__ == "__main__":
    ordinary = json.loads((F / "column_upper.valid.json").read_text())
    raw = {
        (r["m"], r["sid"]): r
        for r in map(json.loads, (F / "upper_tree.jsonl").read_text().splitlines())
    }
    plans = {}
    for group in PAIRS.values():
        for m in (40, 48, 56, 64, 128, 256, 512):
            for (n, b), ids in group.items():
                shape = m, n, b, 2048, 2112, 2112
                key = "gfx1151/" + "/".join(map(str, shape))
                if key in ordinary:
                    continue
                plans[key] = candidates(shape, [raw[m, sid] for sid in ids])
                print(key, len(plans[key]))
    assert len(plans) + len(ordinary) == 36 and min(map(len, plans.values())) >= 4
    write(F / "split_upper.json", plans)
