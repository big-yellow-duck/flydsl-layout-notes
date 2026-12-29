"""Compile global and LDS scale-table reads for the existing WMMA schedules."""

import argparse
import json
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from common import append, digest, load
from compile_panels import operands
from flydsl.compiler.kernel_function import CompilationContext
from inspect_presets import opcodes

from cases import ROOT
from wmma_table import eligible, mark

LAYOUTS = ROOT / "wmma.json"


def tasks(path=LAYOUTS):
    plans = json.loads(path.read_text())
    cases = {}
    for key, plan in plans.items():
        model, size = key.split("-")
        for gate, t in zip((True, False), plan[:2], strict=True):
            if not eligible(t):
                continue
            down = plan[1]
            f, u = down[-2:] if len(down) == 7 else (0, 0)
            wide = int(bool((f >> 59) & 1 or (f >> 61) & 1 and not f & 128))
            wide += 2 * ((u >> 87) & 15)
            meta = bool(f >> 62)
            for layout in range(4):
                cases.setdefault(
                    (model, gate, tuple(t), layout, wide, meta), []
                ).append(int(size))
    return list(cases.items())


def initialize(path):
    global MODULE
    torch.set_num_threads(1)
    MODULE = load(path)


def compile_one(job):
    (model, gate, tile, mode, wide, meta), sizes = job
    config = mark(tile, mode)
    finish = MODULE._commit(config)
    config = (*config[:6], config[6] & ~((15 << 144) if finish else (127 << 117)))
    args = list(operands(MODULE, model, gate, config))
    if mode:
        args[4] = torch.empty(2 * 256, dtype=torch.float32)
    if not gate:
        windows = (tile[5] >> 21) & 63 or 1
        width = args[10] // windows
        if windows > 1:
            args[2] = args[2][:, :width]
            args[3] = args[3][:, :width]
            args[9] = torch.empty((256, width), dtype=torch.bfloat16)
            args[10] = width
    if finish:
        counters = torch.empty(256, dtype=torch.int32)
        encoded = torch.empty(
            (256, args[10]), dtype=torch.float8_e4m3fn if gate else torch.bfloat16
        )
        args[-2] = config, finish, wide, meta
        args[10:10] = [counters, encoded, args[1], args[5]]
        fn = MODULE._launch_commit_impl
    else:
        fn = MODULE._launch_panel_impl
    fn._mem_cache.clear()
    minimum = 0 if finish else MODULE._minimum(config)
    with CompilationContext.compile_hints({"waves_per_eu": minimum} if minimum else {}):
        fn._compile_only(*args)
    (obj,) = fn._mem_cache.values()
    info = obj._ir_text.split('bin = "', 1)[0]
    assert "gfx1201" in info and not torch.cuda.is_initialized()
    data = {k: int(v) for k, v in re.findall(r"([a-z_]+) = (\d+) : i64", info)}
    record = {
        "model": model,
        "stage": "gate" if gate else "down",
        "sizes": sizes,
        "tile": tile,
        "mode": mode,
    }
    for key in (
        "private_segment_fixed_size",
        "sgpr_spill_count",
        "vgpr_spill_count",
        "vgpr_count",
        "sgpr_count",
        "group_segment_fixed_size",
    ):
        record[key] = data[key]
    if not blocked(record):
        record.update(opcodes(obj._ir_text, "panel"))
        if mode:
            assert record["scale_conversions"] == record["paired_conversions"] == 0, (
                record
            )
    return record


def blocked(r):
    return bool(
        r["vgpr_spill_count"]
        or r["sgpr_spill_count"]
        or r["private_segment_fixed_size"]
        or r["group_segment_fixed_size"] > 65536
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--layouts", type=Path, default=LAYOUTS)
    args = p.parse_args()
    work = tasks(args.layouts)
    meta = {
        "arch": "gfx1201",
        "source": digest(args.source),
        "layouts": digest(args.layouts),
        "driver": digest(__file__),
        "jobs": len(work),
    }
    count = 0
    failed = 0
    if args.out.is_file():
        with args.out.open() as f:
            assert next(map(json.loads, f)) == meta
            for r in map(json.loads, f):
                failed += blocked(r)
                count += 1
    else:
        append(args.out, meta)
    print("Checking", len(work), "jobs", count, "done", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(args.source,),
    ) as pool:
        for n, r in enumerate(pool.map(compile_one, work[count:]), count + 1):
            append(args.out, r)
            failed += blocked(r)
            if n % 10 == 0 or n == len(work):
                print(n, "of", len(work), failed, "blocked", flush=True)


if __name__ == "__main__":
    main()
