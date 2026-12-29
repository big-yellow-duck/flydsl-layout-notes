"""Repeat offline code generation for paired presets whose instructions can vary."""

import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import inspect_presets as compiler
import torch
from common import MOE, RESULTS, SHAPES, append, digest
from flydsl.utils import env
from selection import effective
from tune import rows

# These two down projections showed multiple register schedules for a
# single specialization during development. Always repeat both controls.
CONTROLS = {("Qwen3.8-m128", "down"), ("Gemma4-m256", "down")}


def pairs(modules, emitted):
    for key, signature in sorted(emitted.items()):
        level, label, stage, secondary = key
        if level == 8:
            continue
        model, count = label.split("-m")
        h, i, e, top = SHAPES[model]
        shape = int(count), h, e, i, top
        if effective(shape, modules[level]._preset(shape)) != effective(
            shape, modules[8]._preset(shape)
        ):
            continue
        other = (8, label, stage, secondary)
        if (label, stage) in CONTROLS or emitted[other] != signature:
            yield key, other


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--original", type=Path, default=RESULTS / "presets-isa.jsonl")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if os.environ.get("FLYDSL_GPU_ARCH") != "gfx1201" or env.runtime.enable_cache:
        parser.error("Set FLYDSL_GPU_ARCH=gfx1201 and FLYDSL_RUNTIME_ENABLE_CACHE=0.")
    if args.rounds < 4 or args.out.exists():
        parser.error("Use a fresh output and at least four rounds.")
    compiler.initialize(args.lessons)
    data = rows(args.original)
    original = next(data)
    assert original["driver"] == digest(compiler.__file__)
    assert original["modules"] == {
        str(k): digest(v.__file__) for k, v in compiler.MODULES.items()
    }
    emitted = {
        (r["index"], r["label"], r["stage"], r["secondary"]): r["instruction_sha256"]
        for r in data
    }
    controls = list(pairs(compiler.MODULES, emitted))
    tasks = [
        (level, name, stage == "gate", int(secondary))
        for _ in range(args.rounds)
        for pair in controls
        for level, name, stage, secondary in pair
    ]
    append(
        args.out,
        {
            "arch": original["arch"],
            "original": digest(args.original),
            "driver": digest(__file__),
            "rounds": args.rounds,
            "disk_cache": env.runtime.enable_cache,
        },
    )
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=compiler.initialize,
        initargs=(args.lessons,),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        # Keep every attempt, including variants with different opcode counts.
        for r in pool.map(compiler.inspect, tasks):
            append(args.out, r)
    assert not torch.cuda.is_initialized()
    print(f"{len(controls)} shared projections, {len(tasks)} cold builds")


if __name__ == "__main__":
    main()
