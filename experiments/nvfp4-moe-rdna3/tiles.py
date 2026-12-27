"""Sensitivity to vLLM's exposed NVFP4 launch settings, with no changes to vLLM."""

import argparse
import math
import sys
from pathlib import Path

import compare
import replay
import torch
from triton.runtime.errors import OutOfResources


def settings(tokens):
    """Build a small search space for this device. Both projections share M."""
    rows = (
        (16, 32) if tokens <= 128 else (16, 32, 64) if tokens <= 1024 else (32, 64, 128)
    )
    for m in rows:
        for n, k, w in (
            (16, 64, 1),
            (32, 64, 2),
            (64, 32, 2),
            (64, 64, 4),
            (64, 128, 4),
            (128, 64, 4),
        ):
            if m > 32 and w == 1:
                continue
            for compact in (False, True):
                yield (
                    f"{m}x{n}x{k}w{w}c{int(compact)}",
                    {
                        "BLOCK_SIZE_M": m,
                        "BLOCK_SIZE_N": n,
                        "BLOCK_SIZE_K": k,
                        "GROUP_SIZE_M": 1,
                        "num_warps": w,
                        "num_stages": 2,
                        "COMPACT_SCALE_LOAD": compact,
                    },
                )
    # A second pass explores the longer K windows that led the first
    # decode screen, plus grouped M tiles on denser inputs.
    for m in rows:
        for n, k, w, group in (
            (16, 128, 1, 1),
            (32, 128, 2, 1),
            (32, 256, 4, 1),
            (64, 128, 8, 1),
            (64, 256, 8, 1),
            (128, 128, 8, 1),
            (32, 64, 2, 4),
            (64, 64, 4, 4),
            (64, 128, 4, 4),
        ):
            if m > 32 and w == 1:
                continue
            yield (
                f"{m}x{n}x{k}w{w}c1g{group}",
                {
                    "BLOCK_SIZE_M": m,
                    "BLOCK_SIZE_N": n,
                    "BLOCK_SIZE_K": k,
                    "GROUP_SIZE_M": group,
                    "num_warps": w,
                    "num_stages": 2,
                    "COMPACT_SCALE_LOAD": True,
                },
            )


def trial(name, ckpt, dense, args):
    stream = torch.cuda.current_stream()
    gpu = compare.inputs(name, ckpt)
    ids = gpu[-1]
    weights = gpu[-2]
    tokens = len(ids)
    active = int((ids.flatten().bincount() > 0).sum())
    copies = math.ceil(64 * 2**20 / (active * compare.H * compare.I * 3 * 9 // 16))
    buffers = [ckpt] + [tuple(x.clone() for x in ckpt) for _ in range(copies - 1)]
    base_ids = ids.clone()
    base_weights = weights.clone()
    new_ids = (ids + 1) % compare.E
    new_weights = weights.flip(1)
    ref = compare.reference(gpu, dense)
    other = compare.reference((*gpu[:-2], new_weights, new_ids), dense)
    lesson = replay.choose(tokens)
    module = replay.solution(lesson)
    result = {
        "tokens": tokens,
        "active": active,
        "copies": copies,
        "lesson": lesson,
        "sha256": compare.digest(
            compare.REPLAYS / (compare.CASES.get(name, name) + ".npz")
        ),
        "configs": {},
        "rejected": {},
        "max_error": {},
    }
    launches = {}
    # Retain outputs and external allocations until the last graph replay.
    holders = []
    for key, options in [("selected", None), ("triton", None), *settings(tokens)]:
        functions = []
        for checkpoint in buffers:
            operands = (gpu[0], *checkpoint, *gpu[-2:])
            if key == "selected":
                launch, _ = compare.fly(module, operands)
            else:
                # This dictionary is private to this vLLM call. The closure
                # uses it for both alignment and the two projections.
                launch, config = compare.triton(operands)
                if options is not None:
                    config.update(options)
                result["configs"][key] = dict(config)
            functions.append(launch)
        try:
            for f in functions:
                compare.check(f(), ref)
        except OutOfResources as error:
            result["rejected"][key] = str(error)
            continue
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = [f() for f in functions]
        errors = []
        for idx, ws, target in (
            (new_ids, new_weights, other),
            (base_ids, base_weights, ref),
        ):
            ids.copy_(idx)
            weights.copy_(ws)
            for out in outputs:
                out.fill_(float("nan"))
            graph.replay()
            errors.append(max(compare.check(out, target) for out in outputs))
        result["max_error"][key] = errors
        holders.append((functions, outputs))
        launches[key] = graph.replay
    for launch in launches.values():
        for _ in range(3):
            launch()
    stream.synchronize()
    repeats = 8 if tokens <= 4 else 3 if tokens <= 128 else 1
    result.update(
        compare.measure(
            launches, stream, args.rounds, repeats, args.seed + tokens, copies
        )
    )
    times = result["median_us"]
    best = min((k for k in times if k != "selected"), key=times.get)
    result["comparisons"] = [
        compare.compare(result, k, "selected") for k in ("triton", best)
    ]
    print(name, best, times[best], times["selected"], file=sys.stderr, flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", default=["d1", "d64", "m316", "m1224", "p8k"])
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--seed", type=int, default=8903)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        p.error("Use a positive even number of rounds")
    args.variants = ["triton", "selected"]
    data = replay.report(args)
    data["cases"] = {}
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        ckpt = compare.tensors()
        dense = compare.expand(ckpt)
        for name in args.cases:
            data["cases"][name] = trial(name, ckpt, dense, args)
            replay.save(data, args.output)


if __name__ == "__main__":
    main()
