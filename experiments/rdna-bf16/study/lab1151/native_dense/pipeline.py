"""APU-only sweep of staged copies and half-wave exchange at fixed K order.

The ordinary pipeline uses a workgroup-based K start, so for the single
row tile the group index is the 16-column tile number. Multi-row cases
need a separately calibrated K shift. The lane-exchange candidate uses
an existing module through a private resolver until it qualifies.
"""

import csv
import json
import runpy
import sys
from itertools import product
from pathlib import Path

from . import search
from .grid import ALL, BASE, KEPT, LARGE, SIZES, key, write

DEST = BASE / "pipeline"


def profiles():
    for bk, cache in product((128, 64), (0, 6)):
        for order in range(5, 17):
            for stage in (1, 2) if order < 10 else (2,):
                for direct in (0, 1, 2) if stage == 1 else (0,):
                    yield {
                        "kernel": "pipeline",
                        "group_tile_m": 16,
                        "group_tile_n": 16,
                        "waves_m": 1,
                        "waves_n": 1,
                        "stage_k": bk,
                        "group_m": 1,
                        "group_n": 1,
                        "stages": stage,
                        "schedule": order,
                        "rotate": 128 // bk,
                        "direct": direct,
                        "pad": -1,
                        "right_cache_modifier": cache,
                        "left_cache_modifier": 0,
                        "store_cache": 3,
                        "specialize": 0,
                    }
    for bk, move, pack in product((32, 64, 128), (0, 1, 2, 3), (1, 2, 3)):
        for order in (0, 1):
            yield {
                "kernel": "xlane",
                "tile_m": 16,
                "tile_n": 16,
                "stage_k": bk,
                "waves": 1,
                "move": move,
                "pack": pack,
                "cache": 0,
                "rotate": 128 // bk,
                "schedule": order,
                "store_cache": 3,
            }


def candidates():
    rows = {k: [] for k in (256, 2048, 4096, 8192)}
    seen = set()
    with (DEST / "explore.csv").open() as f:
        for r in csv.DictReader(f):
            k = int(r["key"].split("/")[3])
            assert int(r["wavefront_size"]) == 32 and int(r["wmma"]) > 0
            assert r["kernel"] in ("pipeline", "xlane")
            if any(
                int(r[c])
                for c in (
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "private_segment_fixed_size",
                    "scratch",
                )
            ):
                continue
            spec = json.loads(r["spec"])
            if (k, r["digest"]) not in seen:
                seen.add((k, r["digest"]))
                rows[k].append(spec)
    for k, plans in rows.items():
        print(
            "K",
            k,
            "unique",
            len(plans),
            "lane-exchange",
            sum(s["kernel"] == "xlane" for s in plans),
        )
        assert plans
    return {key(s, 8): rows[SIZES[s][1]] for s in ALL}


def shortlist():
    pool = json.loads((DEST / "pool.json").read_bytes())
    search.BASE = DEST
    results = search.read(pool, "screen", single=True, synthetic=True)
    previous = json.loads((BASE / "short.json").read_bytes())
    trial = {}
    for name, board in search.rank(pool, [results]):
        (sid,) = [s for s in ALL if key(s, 8) == name]
        if not board:
            continue
        selected = [t[-1] for t in board[:4]]
        for kind in ("pipeline", "xlane"):
            group = [t[-1] for t in board if t[-1]["kernel"] == kind]
            if group and group[0] not in selected:
                selected.append(group[0])
        for m in KEPT:
            if m < 6 and sid not in LARGE:
                continue
            tag = key(sid, m)
            trial[tag] = selected + previous[tag][:2]
    return trial


def install():
    from lab1100.rdna_linear.execute import reuse_launch
    from lab1100.rdna_linear.xlane import XLane, matmul_xlane

    def resolver(base):
        def resolve(spec):
            if spec["kernel"] == "xlane":
                return reuse_launch(matmul_xlane), XLane(
                    **{k: v for k, v in spec.items() if k != "kernel"}
                )
            return base(spec)

        return resolve

    from lab1151.rdna_linear import ops as codegen

    from rdna_linear import ops

    ops.resolve = resolver(ops.resolve)
    codegen.resolve = resolver(codegen.resolve)


def main():
    action = sys.argv.pop(1)
    if action == "grid":
        DEST.mkdir(exist_ok=True)
        plans = {key(s, 8): list(profiles()) for s in (109, 24, 111, 155)}
        write(DEST / "explore.json", plans)
        print("offline builds", sum(map(len, plans.values())))
    elif action == "prune":
        write(DEST / "pool.json", candidates())
    elif action == "nominate":
        write(DEST / "short.json", shortlist())
    elif action == "trial":
        install()
        runpy.run_module("native_dense.trial", run_name="__main__")
    elif action == "isa":
        install()
        import isa

        out, src = map(Path, sys.argv[1:])
        assert not out.exists()
        isa.main([src], out)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
