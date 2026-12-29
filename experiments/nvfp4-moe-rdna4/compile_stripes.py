"""Compile the split-K candidates, rejecting scratch spills before the GPU screen."""

import argparse
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from common import SHAPES, append, digest, load
from compile_panels import operands
from tune import rows


def proposals(gate):
    for bm, split in [
        (16, 2),
        (16, 4),
        (16, 8),
        (32, 1),
        (32, 2),
        (32, 4),
        (48, 2),
        (64, 2),
    ]:
        if bm == 64 and gate:
            continue
        for mode in (1, 2, 3):
            for flags in (0, 2, 4, 6, 7, 8, 10, 14, 32, 34, 38, 46, 64, 66, 70):
                if split == 1 and flags & (4 | 64):
                    continue
                if mode == 3 and flags & 64:
                    continue
                yield bm, 100 + mode + 4 * flags, False, split
            for flags in (1, 3, 9, 11, 15, 33, 35, 39, 43, 47, 67, 71):
                if split == 1 and flags & (4 | 64):
                    continue
                if bm > 32 and mode != 1:
                    continue
                yield bm, 100 + mode + 4 * flags, False, split
            if not gate and bm <= 32:
                for flags in (
                    16,
                    18,
                    19,
                    22,
                    23,
                    26,
                    27,
                    30,
                    31,
                    50,
                    51,
                    54,
                    55,
                    62,
                    63,
                ):
                    if split == 1 and flags & 4:
                        continue
                    yield bm, 100 + mode + 4 * flags, False, split


def initialize(file):
    global SOURCE
    torch.set_num_threads(1)
    SOURCE = load(file)


def compile_one(request):
    model, gate, config = request
    fn = SOURCE._launch_stripe_impl
    fn._mem_cache.clear()
    fn._compile_only(*operands(SOURCE, model, gate, config))
    (entry,) = fn._mem_cache.values()
    meta = entry._ir_text.split('bin = "', 1)[0]
    assert "gfx1201" in meta and not torch.cuda.is_initialized()
    data = {k: int(v) for k, v in re.findall(r"([a-z_]+) = (\d+) : i64", meta)}
    return {
        "model": model,
        "stage": "gate" if gate else "down",
        "config": config,
        **{
            k: data[k]
            for k in (
                "vgpr_count",
                "vgpr_spill_count",
                "private_segment_fixed_size",
                "sgpr_count",
                "sgpr_spill_count",
                "group_segment_fixed_size",
            )
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    header = {
        "source": digest(args.source),
        "kind": "stripes",
        "driver": digest(__file__),
    }
    done = set()
    if args.out.is_file():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["stage"] == "gate", tuple(r["config"])) for r in data}
    else:
        append(args.out, header)
    todo = []
    for model in args.models:
        for gate in (True, False):
            for layout in proposals(gate):
                if (model, gate, layout) not in done:
                    todo.append((model, gate, layout))
    print(len(todo), "new specializations", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(args.source,),
    ) as pool:
        for j, r in enumerate(pool.map(compile_one, todo)):
            append(args.out, r)
            if j % 100 == 0:
                print(
                    j, r["model"], r["stage"], r["config"], r["vgpr_count"], flush=True
                )


if __name__ == "__main__":
    main()
