"""Trim padded activation reads and WMMA row bands at expert boundaries."""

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
from tune import best, rows, variants

SIZES = (256, 512, 1024, 2048, 4096, 8192)


def layouts(ranks, model, gate):
    def choices():
        for size in SIZES:
            for p in ranks[model, size]:
                cfg = p[int(not gate)]
                if len(cfg) == 7:
                    yield cfg
                    break
        for size in SIZES:
            for p in ranks[model, size][:12]:
                cfg = p[int(not gate)]
                if len(cfg) == 7:
                    yield cfg

    bases = {}
    for cfg in choices():
        bases.setdefault(cfg[:5], cfg)
    for bm, bn, bk, gm, gn, flags, u in list(bases.values())[:10]:
        # Use the full output extent for an isolated projection.
        flags &= ~(1023 << 17)
        for skip in range(4):
            if skip == 1 and flags & 64:
                continue
            for flex in range(4):
                if flex and gm == 16:
                    continue
                if flex == 2 and gm == 32:
                    continue
                if gm == bm and flex == 3:
                    continue
                yield bm, bn, bk, gm, gn, flags + (skip << 55) + (flex << 57), u


def prepare(args):
    meta = {
        "source": digest(args.source),
        "kind": "partial",
        "driver": digest(__file__),
        "first": digest(args.first),
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == meta
        done = {(r["model"], r["stage"] == "gate", tuple(r["config"])) for r in data}
    else:
        append(args.out, meta)
    ranks = best([args.first])
    pending = [
        (name, gate, cfg)
        for name in SHAPES
        for gate in (True, False)
        for cfg in layouts(ranks, name, gate)
        if (name, gate, cfg) not in done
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


def options(model, m, old, stages):
    g, d, _, finish = old
    yield old

    def challengers(current, stage):
        ranked = stages[model, m, stage]
        yield from ranked[:4]
        if len(current) != 7:
            return
        for flags in unique((cfg[5] >> 55 for cfg in ranked if cfg[5] >> 55), 5):
            if flags % 4 == 1 and current[5] & 64:
                continue
            yield (*current[:5], current[5] + (flags << 55), current[6])
        for cfg in ranked[:3]:
            if cfg[5] >> 55 and current[5] >> 47:
                # Reuse the fast epilogue without changing the screened panel.
                feature = current[5] >> 47 & 127
                yield (*cfg[:5], cfg[5] + (feature << 47), cfg[6])

    gates = list(challengers(g, "gate"))
    downs = list(challengers(d, "down"))
    for gate in gates:
        yield gate, d, False, finish
    for down in downs:
        yield g, down, False, finish
    for gate in gates[:3]:
        for down in downs[:3]:
            yield gate, down, False, finish


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--stages", type=Path, default=RESULTS / "partial.jsonl")
    parser.add_argument("--first", type=Path, default=RESULTS / "shortlist.jsonl")
    parser.add_argument("--base", type=Path, default=RESULTS / "resolved.jsonl")
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--time-us", type=int, default=5600)
    args = parser.parse_args()
    if args.compile:
        prepare(args)
        return
    mod = load(args.source)
    baseline = decisions(args.base)
    stages = projections([args.stages])
    meta = {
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
        assert next(data) == meta
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, meta)
    for model in SHAPES:
        for m in SIZES:
            if (model, m) in done:
                continue
            choices = options(model, m, baseline[model, m][1], stages)
            plans = list(dict.fromkeys(map(canonical, choices)))
            case = matched_inputs(model, m, mib=256)
            assert case[-2] == samples(model, m)["counts"]
            random.Random(case[-1]).shuffle(plans)
            result = variants(mod, model, m, case, plans, args.rounds, args.time_us)
            append(args.out, result)
            del case


if __name__ == "__main__":
    main()
