"""Compile panel candidates on the CPU, checking code object metadata before timing."""

import argparse
import json
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from common import ACT, SHAPES, append, digest, load
from panels import proposals


def operands(p, model, gate, config):
    # The tensor types and ranks match the real call. All extents are dynamic.
    def empty(*dims, dtype=torch.int32):
        return torch.empty(dims, device="cpu", dtype=dtype)

    h, i, e, top = SHAPES[model]
    n, k = (i, h) if gate else (h, i)
    rows = 256
    width = n * 2 if gate else n
    fused = not gate and len(config) == 7 and (config[6] >> 64) & 1
    return (
        empty(rows, k, dtype=torch.bfloat16 if fused else torch.float8_e4m3fn),
        empty(rows, dtype=torch.float32),
        empty(2, width, k // 2, dtype=torch.uint8),
        empty(2, width, k // 16, dtype=torch.uint8),
        empty(2, dtype=torch.float32),
        empty(rows),
        empty(e, 3),
        empty(3),
        empty(rows, dtype=torch.float32),
        empty(rows, n, dtype=torch.bfloat16),
        n,
        k,
        top,
        p._gate_activation(ACT.get(model, "silu")) if gate else p.DOWN,
        config,
        p.fx.Stream(),
    )


def initialize(path):
    global SOURCE
    torch.set_num_threads(1)
    SOURCE = load(path)


def compile_one(request):
    model, gate, config = request
    fn = SOURCE._launch_panel_impl
    fn._mem_cache.clear()
    fn._compile_only(*operands(SOURCE, model, gate, config))
    (entry,) = fn._mem_cache.values()
    meta = entry._ir_text.split('bin = "', 1)[0]
    if "gfx1201" not in meta or torch.cuda.is_initialized():
        raise RuntimeError("Use FLYDSL_GPU_ARCH=gfx1201 for CPU-only compilation")
    asm = {k: int(v) for k, v in re.findall(r"([a-z_]+) = (\d+) : i64", meta)}
    return {
        "model": model,
        "stage": "gate" if gate else "down",
        "config": config,
        **{
            k: asm[k]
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
    parser.add_argument("kind")
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    header = {
        "source": digest(args.source),
        "kind": args.kind,
        "driver": digest(__file__),
    }
    done = set()
    if args.out.is_file():
        with args.out.open() as fh:
            assert json.loads(next(fh)) == header
            for r in map(json.loads, fh):
                done.add((r["model"], r["stage"] == "gate", tuple(r["config"])))
    else:
        append(args.out, header)
    todo = []
    for model in args.models:
        h, i, _, _ = SHAPES[model]
        for gate in [True] if args.kind == "separate" else [True, False]:
            n, k = (i, h) if gate else (h, i)
            for config in dict.fromkeys(proposals(args.kind, gate, n, k)):
                if (model, gate, config) not in done:
                    todo.append((model, gate, config))
    print(len(todo), "new specializations", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(args.source,),
    ) as pool:
        for j, item in enumerate(pool.map(compile_one, todo)):
            append(args.out, item)
            if j % 20 == 0:
                print(
                    j,
                    item["model"],
                    item["stage"],
                    item["config"],
                    item["vgpr_count"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
