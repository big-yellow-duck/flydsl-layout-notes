"""Measure graph latency to read one projection's packed weight and scale bytes."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl
from catalog import PROJECTIONS


@triton.jit
def checksum(x, out, size, BLOCK: tl.constexpr, TAIL: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    if TAIL:
        words = tl.load(x + offsets, mask=offsets < size, other=0)
    else:
        words = tl.load(x + offsets)
    tl.store(out + pid, tl.sum(words, axis=0))


def measure(n, k, seed):
    words = n * k * 9 // 64
    count = 2 * triton.cdiv(64 * 1024**2, words * 4)
    torch.manual_seed(seed)
    x = torch.randint(-32768, 32768, (count, words), device="cuda", dtype=torch.int32)
    expected = x.sum(dim=1)
    launches = []
    for block in (512, 1024, 2048, 4096, 8192):
        for waves in (2, 4):
            grid = (triton.cdiv(words, block),)
            out = torch.empty((count, grid[0]), device="cuda", dtype=torch.int32)
            run = checksum[grid]
            args = (words, block, bool(words % block))
            kernel = run(x[0], out[0], *args, num_warps=waves)
            if kernel.n_spills:
                continue
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                for j in range(count):
                    run(x[j], out[j], *args, num_warps=waves)
            graph.replay()
            assert torch.equal(expected, out.sum(dim=1))
            launches.append(
                (
                    graph,
                    out,
                    {
                        "block": block,
                        "waves": waves,
                        "registers": kernel.n_regs,
                        "spills": kernel.n_spills,
                        "us": [],
                    },
                )
            )
    rng = random.Random(seed)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(23):
        rng.shuffle(launches)
        for graph, _, sample in launches:
            graph.replay()
            events[0].record()
            for _ in range(3):
                graph.replay()
            events[1].record()
            events[1].synchronize()
            if i >= 3:
                sample["us"].append(
                    events[0].elapsed_time(events[1]) * 1e3 / (count * 3)
                )
    samples = [entry[2] for entry in launches]
    best = min(samples, key=lambda v: median(v["us"][:7]))
    print(
        n, k, best["block"], best["waves"], round(median(best["us"][7:]), 3), flush=True
    )
    return {"n": n, "k": k, "count": count, "seed": seed, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    gpu = torch.cuda.get_device_properties(0)
    shapes = sorted(
        PROJECTIONS, key=lambda shape: shape[0] * shape[1], reverse=bool(args.index)
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = [measure(n, k, 18970 + i) for i, (n, k) in enumerate(shapes)]
    data = {
        "index": args.index,
        "device": gpu.name,
        "arch": gpu.gcnArchName,
        "triton": triton.__version__,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "rows": rows,
    }
    args.output.write_text(json.dumps(data))


if __name__ == "__main__":
    main()
