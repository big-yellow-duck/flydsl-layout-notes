"""Check instruction choices for FP32 activation and BF16 stores in the WMMA epilogue."""

import argparse
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from compile_panels import compile_one, initialize
from confirm import decisions
from rank import canonical, projections, unique
from shortlist import window
from tune import rows, variants

SIZES = (512, 1024, 2048, 4096, 8192)
SCREENS = ("core", "issue", "group", "geometry", "pipeline", "wide", "cluster")


def layouts(stages, model, side):
    chosen = {}
    for m in reversed(SIZES):
        ranked = stages[model, m, side]
        chosen.setdefault(ranked[0][:5], ranked[0])
    for m in reversed(SIZES):
        for cfg in stages[model, m, side][:8]:
            chosen.setdefault(cfg[:5], cfg)
    for bm, bn, bk, gm, gn, flags, u in list(chosen.values())[:7]:
        # Phase bits request reciprocal, BF16 rounding, static strides, 2D grid,
        # early route loads, power-of-two route shifts and narrowed stores.
        modes = (
            (
                0,
                1,
                2,
                3,
                4,
                5,
                7,
                8,
                12,
                13,
                15,
                16,
                23,
                31,
                32,
                37,
                47,
                64,
                67,
                71,
                79,
                111,
            )
            if side == "gate"
            else (0, 4, 8, 12, 16, 20, 28, 64, 68, 72, 76, 84, 92)
        )
        for mode in modes:
            if side == "gate" and SHAPES[model][-1] != 8 and mode & 32:
                continue
            yield (bm, bn, bk, gm, gn, flags + (mode << 47), u)


def prepare(args):
    data = [RESULTS / f"{n}.jsonl" for n in SCREENS]
    meta = {
        "source": digest(args.source),
        "kind": "epilogue",
        "driver": digest(__file__),
        "stages": [digest(d) for d in data],
    }
    done = set()
    if args.out.exists():
        records = rows(args.out)
        assert next(records) == meta
        done = {(r["model"], r["stage"] == "gate", tuple(r["config"])) for r in records}
    else:
        append(args.out, meta)
    stages = projections(data)
    pending = [
        (model, side == "gate", cfg)
        for model in SHAPES
        for side in ("gate", "down")
        for cfg in layouts(stages, model, side)
        if (model, side == "gate", cfg) not in done
    ]
    print(len(pending), "pending", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize,
        initargs=(args.source,),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        for j, record in enumerate(pool.map(compile_one, pending)):
            append(args.out, record)
            if j % 20 == 0:
                print(
                    j,
                    record["model"],
                    record["stage"],
                    record["vgpr_count"],
                    flush=True,
                )


def nominees(old, stages, model, m):
    yield old
    g, d, _, post = old
    h = SHAPES[model][0]

    def side(op, name):
        ranked = stages[model, m, name]
        yield from ranked[:4]
        if len(op) != 7:
            return
        for flags in unique((cfg[5] >> 47 for cfg in ranked if cfg[5] >> 47), 4):
            yield (*op[:5], op[5] + (flags << 47), op[6])
        if name == "down":
            count = op[5] // (1 << 21) % 64
            if count > 1:
                for cfg in ranked[:3]:
                    yield window(cfg, h, count)

    gates = list(side(g, "gate"))
    downs = list(side(d, "down"))
    for gate in gates:
        yield gate, d, False, post
    for down in downs:
        yield g, down, False, post
    for gate in gates[:2]:
        for down in downs[:2]:
            yield gate, down, False, post
    if len(g) == 7 and len(d) == 7:
        for gate in gates[4:6]:
            for down in downs[4:6]:
                yield gate, down, False, post


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--stages", type=Path, default=RESULTS / "epilogue.jsonl")
    parser.add_argument("--base", type=Path, default=RESULTS / "third.jsonl")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--time-us", type=int, default=5900)
    args = parser.parse_args()
    if args.compile:
        prepare(args)
        return
    mod = load(args.source)
    base = decisions(args.base)
    stages = projections([args.stages])
    header = {
        "device": device(),
        "driver": digest(__file__),
        "source": digest(args.source),
        "base": digest(args.base),
        "stages": digest(args.stages),
        "time_us": args.time_us,
        "rounds": args.rounds,
        "mib": 256,
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, header)
    for model in SHAPES:
        for m in SIZES:
            if (model, m) in done:
                continue
            options = nominees(base[model, m][1], stages, model, m)
            opts = list(dict.fromkeys(map(canonical, options)))
            case = matched_inputs(model, m, mib=256)
            assert case[-2] == samples(model, m)["counts"]
            random.Random(case[-1]).shuffle(opts)
            result = variants(mod, model, m, case, opts, args.rounds, args.time_us)
            append(args.out, result)
            del case


if __name__ == "__main__":
    main()
