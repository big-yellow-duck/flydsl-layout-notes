"""Fit launch tile widths and K rotations to the measured stock signature."""

import argparse
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab1100.rdna_linear.projection import WMMAScheduleConfig
from lab1100.rdna_linear.row_dot import RowDotConfig
from lab1151.paired_study.prepare import prepare
from nominate import PAIRS, F, packed, write


def matches(signature, bn, step):
    return all(
        start == (i // (bn // 16) * step) % 128 for i, start in enumerate(signature)
    )


def read(source):
    import json

    out = {}
    for rec in map(json.loads, source.read_text().splitlines()):
        if rec["mixed_cols"] or rec["mixed_rows"] or rec["rotated"] != [0, 0]:
            continue
        samples = rec["n"] // 16
        out[rec["m"], rec["sid"]] = (rec["starts"] * samples)[:samples]
    return out


def widths(signature, second):
    for bn in (16, 32, 64, 128):
        if second and len(second) * 16 % bn and len(second) * 16 >= bn:
            continue
        for bk in (128, 64, 32, 256):
            for offset in range(9):
                step = bk // 16 * offset
                if matches(signature, bn, step) and (
                    not second or matches(second, bn, step)
                ):
                    yield bn, bk, offset
                    break


def generate(m, n, b, profile, mat, bias, limit):
    main = profile.get((m, mat))
    aux = profile.get((m, bias))
    hybrid = m <= 5
    if not main or (not aux and not hybrid):
        return []
    geometries = list(widths(main, aux))
    if not geometries:
        return []
    rng = Random(61917 + m * 71 + n)
    shape = (m, n, b, 2048, 2112, 2112)
    proposals = defaultdict(list)
    seen = set()

    def add(kind, config, order):
        spec = {"config": config, "order": order}
        key = packed(spec)
        if key in seen:
            return
        try:
            prepare(shape, spec)
        except (KeyError, ValueError, TypeError):
            return
        seen.add(key)
        proposals[kind].append(spec)

    for i in range(140):
        bn, bk, offset = geometries[i % len(geometries)]
        order = rng.choice([0, 1, 2] if b != 640 else [0, 1])
        waves = rng.choice([w for w in (1, 2, 4) if bn % (16 * w) == 0])
        direct = (0, 1, 0, 1, 3, 2)[(i // len(geometries)) % 6]
        cache = rng.choice((0, 0, 1, 3, 6))
        cfg = asdict(
            WMMAScheduleConfig(
                group_tile_n=bn,
                waves_n=waves,
                stage_k=bk,
                rotate=offset,
                group_m=1,
                pad=-1,
                right_cache_modifier=cache,
                store_cache=0,
                direct=direct,
                schedule=rng.randrange(6),
                stages=1 if i < 6 else rng.choice((1, 1, 2)),
            )
        )
        if hybrid:
            dot = asdict(
                RowDotConfig(cols=1, unroll=rng.choice((1, 2, 4)), cache=6, reduction=4)
            )
            add(
                "hybrid",
                {"kernel": "hybrid_pair", "main": cfg, "auxiliary": dot},
                order,
            )
        else:
            add("wmma", {"kernel": "fixed_wmma", "specialize": 1, **cfg}, order)
            add(
                "lane",
                {
                    "kernel": "pair_lane",
                    "tile_m": 16,
                    "tile_n": bn,
                    "stage_k": bk,
                    "rotate": offset,
                    "schedule": rng.randrange(3),
                    "pack": rng.choice((0, 1, 2, 2, 3)),
                    "move": rng.randrange(4),
                    "cache": cache,
                    "act": 0,
                    "layout": 0,
                    "store_cache": 0,
                    "waves": rng.choice((1, 2, 4)),
                },
                order,
            )
    returns = []
    while len(returns) < limit and any(proposals.values()):
        for group in proposals.values():
            if group and len(returns) < limit:
                returns.append(group.pop(0))
    return returns


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--limit", type=int, default=24)
    p.add_argument("--ms", nargs="+", type=int, default=[2, 3, 4, 5, 6, 7, 8, 16])
    p.add_argument("--tree", default="stock_tree")
    a = p.parse_args()
    profile = read(F / f"{a.tree}.jsonl")
    plan = {}
    for m in a.ms:
        for widths_by_id in PAIRS.values():
            for (n, b), (mat, bias) in widths_by_id.items():
                if m <= 5 and n < 9000:
                    continue
                opts = generate(m, n, b, profile, mat, bias, a.limit)
                key = f"gfx1151/{m}/{n}/{b}/2048/2112/2112"
                print(key, len(opts))
                if opts:
                    plan[key] = opts
    assert plan
    write(F / f"{a.name}.json", plan)


if __name__ == "__main__":
    main()
