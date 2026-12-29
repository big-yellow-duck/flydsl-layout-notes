"""Preparation cost, complete fresh calls, and repeated calls on the same layer."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch
from common import (
    MOE,
    SHAPES,
    append,
    capture,
    device,
    digest,
    lesson,
    load,
    measure,
    paired,
)

from cases import (
    LAYOUTS,
    PLANS,
    ROOT,
    SOURCE,
    TRACES,
    build,
    layouts,
    problem,
    routes,
    verify,
    whole,
)
from palettes import Palette, prepare_palette

KINDS = ("split", "folded", "scale", "expert", "shared")


def creation(case, rounds, batch):
    factors = case[1][0][-2:]
    ops = {}
    keep = {}
    wall = {k: [] for k in KINDS}
    for kind in KINDS:

        def construct(kind=kind):
            keep[kind] = prepare_palette(*factors, kind)

        ops[kind] = capture(construct)
    gpu = measure(ops, rounds, target_us=batch, warmup_us=8000)
    for j in range(rounds):
        for k in KINDS[j % len(KINDS) :] + KINDS[: j % len(KINDS)]:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            t = prepare_palette(*factors, k)
            torch.cuda.synchronize()
            wall[k].append((time.perf_counter_ns() - start) * 1e-3)
            a, b = t.entries, keep[k].entries
            # Both NaN bit patterns denote non-finite scale codes.
            torch.testing.assert_close(
                a.view(torch.float32),
                b.view(torch.float32),
                rtol=0,
                atol=0,
                equal_nan=True,
            )
    return {
        "replay_us": gpu,
        "synchronized_us": wall,
        "storage": {k: v.entries.nbytes for k, v in keep.items()},
    }


def run(label, args, source, oracle):
    model, case, trace = problem(label, args.mib)
    x, banks, _, _, _, counts, seed = case
    native, selected, tuned = layouts(model, len(x))
    targets = routes(case, oracle)
    keep = {}
    checks = {}

    def add(name, record, ref=None):
        keep[name] = record
        checks[name], outputs = verify(record, case, targets, against=ref)
        return outputs

    base = add("original", whole(model, case, source.Plan(*selected), source=source))
    ref = add("native", whole(model, case, native), base)
    storage = {}
    for mode in KINDS:
        if mode == "folded":
            tables = [Palette(mode, p.entries) for p in storage["split"]]
        else:
            tables = build(case, mode)
        storage[mode] = tables
        buffer = mode in ("split", "shared")
        warm = add(mode, whole(model, case, native, tables, buffer=buffer), ref)
        fresh = add(
            mode + "-fresh", whole(model, case, native, fresh=mode, buffer=buffer), ref
        )
        assert all(torch.equal(warm[k], fresh[k]) for k in warm)
        if mode in ("expert", "split", "shared"):
            assert all(torch.equal(warm[k], ref[k]) for k in ref)
    setup = creation(case, args.rounds, args.batch)
    graphs = {k: v[0] for k, v in keep.items()}
    times = measure(
        graphs, args.rounds, target_us=args.batch, copies=len(banks), warmup_us=15000
    )
    pairs = {
        k: {b: paired(times[b], v) for b in ("original", "native")}
        for k, v in times.items()
        if k not in ("original", "native")
    }
    print(
        label,
        len(x),
        len(banks),
        *[
            f"{k} {median(times[k]):.3f}"
            for k in (
                "original",
                "native",
                "split",
                "split-fresh",
                "scale",
                "scale-fresh",
            )
        ],
        flush=True,
    )
    return {
        "label": label,
        "model": model,
        "m": len(x),
        "seed": seed,
        "trace": trace,
        "counts": counts,
        "native": native,
        "bucket": tuned,
        "original": selected,
        "copies": len(banks),
        "creation": setup,
        "checks": checks,
        "us": times,
        "pairs": pairs,
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--suite", choices=("traces", "grid"), default="traces")
    p.add_argument("--rounds", type=int, default=48)
    p.add_argument("--batch", type=int, default=6000)
    p.add_argument("--mib", type=int, default=256)
    args = p.parse_args()
    assert digest(args.source) == PLANS["source"]
    source = load(args.source)
    oracle = lesson(MOE, 4)
    meta = {
        "device": device(),
        "source": digest(args.source),
        "oracle": digest(oracle.__file__),
        "scripts": {
            t.name: digest(t)
            for t in (
                Path(__file__),
                LAYOUTS,
                SOURCE,
                ROOT / "direct.py",
                ROOT / "palettes.py",
                ROOT / "cases.py",
            )
        },
        "suite": args.suite,
        "rounds": args.rounds,
        "batch": args.batch,
        "mib": args.mib,
    }
    done = set()
    if args.out.is_file():
        with args.out.open() as f:
            assert next(map(json.loads, f)) == meta
            done = {r["label"] for r in map(json.loads, f)}
    else:
        append(args.out, meta)
    selections = (
        TRACES
        if args.suite == "traces"
        else [f"{k}-{m}" for k in SHAPES for m in (1, 2, 4, 8, 16)]
    )
    for label in selections:
        if label not in done:
            append(args.out, run(label, args, source, oracle))


if __name__ == "__main__":
    main()
