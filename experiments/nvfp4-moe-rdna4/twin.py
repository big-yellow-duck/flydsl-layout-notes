"""Specialize full descriptors and shorter tails independently without host reads."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import compile_panels
from common import RESULTS, SHAPES, append, digest, load
from panels import valid
from rank import projections
from tune import rows


def layouts(mod, model, gate, measured):
    h, i, _, _ = SHAPES[model]
    n, k = (i, h) if gate else (h, i)
    stage = "gate" if gate else "down"
    keep = {}
    for place in range(9):
        for m in (8192, 2048, 4096, 1024, 512):
            cfg = measured[model, m, stage][place]
            if cfg[0] < 32 or cfg[1] < 64 or cfg[5] & 98304:
                continue
            keep.setdefault(cfg[:5], cfg)
    seen = set()
    for tile in list(keep.values())[:6]:
        bm, bn, bk, gm, gn, f, u = tile
        for cap in sorted({16, 32, 48, 64, 96, bm}):
            if cap > bm or cap >= 96 and cap < bm:
                continue
            for policy in (0, 1, 2, 3, 4, 5, 6, 7, 9):
                method = (cap // 16) + (policy << 5)
                if policy & 8 and gate:
                    continue
                plan = bm, bn, bk, gm, gn, f, u + (method << 17)
                calls = mod._twin(plan, gate, n, k)
                if calls in seen:
                    continue
                if all(valid(gate, n, k, p) for p in calls):
                    seen.add(calls)
                    yield plan, calls


def initialize(path):
    compile_panels.initialize(path)
    mod = compile_panels.SOURCE
    mod._launch_panel_impl = mod._launch_staged_impl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stages", type=Path, default=RESULTS / "epilogue.jsonl")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    meta = {
        "source": digest(args.source),
        "driver": digest(__file__),
        "stages": digest(args.stages),
        "kind": "twin",
    }
    history = {}
    if args.out.is_file():
        data = rows(args.out)
        assert next(data) == meta
        for r in data:
            for sub in r["calls"]:
                history[r["model"], r["stage"] == "gate", tuple(sub["config"])] = sub
    else:
        append(args.out, meta)
    mod = load(args.source)
    measured = projections([args.stages])
    cases = [
        (model, gate, plan, calls)
        for model in SHAPES
        for gate in (True, False)
        for plan, calls in layouts(mod, model, gate, measured)
    ]
    done = {
        (r["model"], r["stage"] == "gate", tuple(r["config"]))
        for r in rows(args.out)
        if "config" in r
    }
    calls = list(
        dict.fromkeys(
            (model, gate, t)
            for model, gate, _, tiles in cases
            for t in tiles
            if (model, gate, t) not in history
        )
    )
    print(len(cases), "plans,", len(calls), "kernels", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize,
        initargs=(args.source,),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        work = {arg: pool.submit(compile_panels.compile_one, arg) for arg in calls}
        for j, (model, gate, plan, tiles) in enumerate(cases):
            if (model, gate, plan) in done:
                continue
            for t in tiles:
                key = model, gate, t
                if key not in history:
                    history[key] = work[key].result()
            both = [history[model, gate, t] for t in tiles]
            report = {
                k: max(c[k] for c in both)
                for k in (
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "private_segment_fixed_size",
                )
            }
            append(
                args.out,
                {
                    "model": model,
                    "stage": "gate" if gate else "down",
                    "config": plan,
                    **report,
                    "calls": both,
                },
            )
            if not j % 50:
                print(j, model, gate, flush=True)


if __name__ == "__main__":
    main()
