"""Compare the 4096-byte pitch against stock and a frozen WMMA baseline."""

import csv
import json
import runpy
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

from native_dense.grid import write

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/dec31/head_pitch"


def key(m, n=248320):
    return f"gfx1151/{m}/{n}/2048/2048"


def make(m):
    for w, j, cache, d in product((8, 4), (1, 2), (6, 0), (1, 2)):
        if m * j * d > 96 or (w == 4 and cache == 0):
            continue
        for stripe, fold in ((1, 1), (0, 0), (0, 1)):
            if not fold and m * j * w > 512:
                continue
            if not stripe and (cache == 0 or d == 2 and j == 2):
                continue
            yield {
                "kernel": "compact_bf16_dot",
                "waves": w,
                "cols": j,
                "cache": cache,
                "chains": d,
                "stripe": stripe,
                "fold": fold,
            }


def resolve(base):
    from lab1151.rdna_linear.execute import reuse_launch

    from . import dot

    def select(spec):
        if spec["kernel"] == "compact_bf16_dot":
            return reuse_launch(dot.matmul), dot.HeadDot(
                **{k: v for k, v in spec.items() if k != "kernel"}
            )
        return base(spec)

    return select


def prune():
    records = defaultdict(list)
    with (BASE / "compact.csv").open() as f:
        for r in csv.DictReader(f):
            if any(
                int(r[k])
                for k in (
                    "private_segment_fixed_size",
                    "scratch",
                    "sgpr_spill_count",
                    "vgpr_spill_count",
                )
            ):
                continue
            assert int(r["wavefront_size"]) == 32 and int(r["dot"]) > 0
            records[r["key"]].append(json.loads(r["spec"]))
    old = json.loads((ROOT / "runs/gwx.json").read_bytes())
    prior = json.loads((ROOT / "runs/isa_base/routes.json").read_bytes())
    for k, plans in records.items():
        print(k, len(plans))
        if k in old:
            candidates = old[k]
            candidates = candidates if isinstance(candidates, list) else [candidates]
            assert len(candidates) == 1
            plans[:0] = candidates
        elif k in prior:
            plans.insert(0, prior[k])
    assert records
    write(BASE / "screen.json", records)


def main():
    action = sys.argv[1]
    if action == "grid":
        BASE.mkdir(exist_ok=True, parents=True)
        plan = {key(m): list(make(m)) for m in (17, 24, 32, 40, 48, 56, 64)}
        print({k: len(v) for k, v in plan.items()})
        write(BASE / "compact.json", plan)
    elif action == "isa":
        import isa

        name = sys.argv[2]
        isa.resolve = resolve(isa.resolve)
        assert not (BASE / (name + ".csv")).exists()
        isa.main([BASE / (name + ".json")], BASE / (name + ".csv"))
    elif action == "prune":
        prune()
    elif action == "trial":
        import common

        common.resolve = resolve(common.resolve)
        sys.argv.pop(1)
        runpy.run_module("evaluate", run_name="__main__")
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
