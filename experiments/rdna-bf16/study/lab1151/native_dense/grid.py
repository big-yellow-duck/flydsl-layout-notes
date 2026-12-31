"""Stock-order WMMA candidates for the captured gfx1151 Qwen4 GEMMs.

Widths 2..5 use native wvSplitK for smaller weights and are covered by
canonical.py. GSU (split sum) and multi-row tiles need separate probes.
"""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

from real_roles import roles

BASE = Path(__file__).resolve().parents[1] / "runs/dec31/dense"
LARGE = (109, 110, 120)
OTHERS = (24, 111, 115, 116, 154, 155)
SIZES = {
    **{k: v[:3] for k, v in roles.items()},
    120: (10240, 2048, 2112),
    154: (256, 8192, 8256),
}
ALL = (*LARGE, *OTHERS)
KEPT = (*range(2, 9), 16)


def key(sid, m):
    n, k, s = SIZES[sid]
    return f"gfx1151/{m}/{n}/{k}/{s}"


def candidates():
    # The column tile must stay 16 wide to preserve the native K start.
    # A tile advances 128 elements per block, modulo the feature count.
    for bk, direct in product((128, 64, 32), (0, 1, 2, 3)):
        for order, stages in (
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (1, 2),
            (4, 2),
        ):
            if direct == 3 and (stages == 2 or order > 3):
                continue
            for right in (0, 6) if order in (0, 1, 4) else (0,):
                yield {
                    "kernel": "wmma_schedule",
                    "group_tile_m": 16,
                    "group_tile_n": 16,
                    "stage_k": bk,
                    "waves_m": 1,
                    "waves_n": 1,
                    "group_m": 1,
                    "direct": direct,
                    "rotate": 128 // bk,
                    "rotate_axis": 2,
                    "stages": stages,
                    "schedule": order,
                    "pad": -1,
                    "left_cache_modifier": 0,
                    "right_cache_modifier": right,
                    "store_cache": 3,
                    "traversal": 0,
                    "cadence": 0,
                }


def make():
    # The generic wrappers specialize the number of K stages, with
    # row/column sizes supplied at launch. Re-verify each finalist.
    return {key(s, 8): list(candidates()) for s in (109, 24, 111, 155)}


def write(path, rows):
    raw = json.dumps(rows, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        assert path.read_text() == raw, path
    else:
        with path.open("x") as f:
            f.write(raw)


def prune():
    blocks = {}
    seen = set()
    with (BASE / "explore.csv").open() as f:
        for r in csv.DictReader(f):
            k, rkey = int(r["key"].split("/")[3]), r["digest"]
            assert int(r["wavefront_size"]) == 32 and int(r["wmma"]) > 0
            if any(
                int(r[a])
                for a in (
                    "scratch",
                    "private_segment_fixed_size",
                    "sgpr_spill_count",
                    "vgpr_spill_count",
                )
            ):
                continue
            if (k, rkey) not in seen:
                blocks.setdefault(k, []).append(json.loads(r["spec"]))
                seen.add((k, rkey))
    assert set(blocks) == {256, 2048, 4096, 8192}
    return {key(s, 8): blocks[SIZES[s][1]] for s in ALL}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prune", action="store_true")
    args = p.parse_args()
    BASE.mkdir(exist_ok=True, parents=True)
    a = prune() if args.prune else make()
    write(BASE / ("pool.json" if args.prune else "explore.json"), a)
    print({k: len(v) for k, v in a.items()})
