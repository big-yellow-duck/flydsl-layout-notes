"""Calibrate streaming reads and dense BF16 multiplication in captured graphs."""

import argparse
import json
import random
import statistics
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _read(x, y, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + offsets)
    tl.store(y + block, tl.sum(values, axis=0, dtype=tl.int32))


def compare(stream, launches, rounds, repeats, seed):
    samples = {k: [] for k in launches}
    graphs = {}
    for name, launch in launches.items():
        launch()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch()
        graphs[name] = graph
        for _ in range(5):
            graph.replay()
        stream.synchronize()

    rng = random.Random(seed)
    order = list(launches)
    for r in range(rounds):
        if r % 2:
            order.reverse()
        else:
            rng.shuffle(order)
        for k in order:
            launch = graphs[k].replay
            stream.synchronize()
            start = time.perf_counter_ns()
            for _ in range(repeats):
                launch()
            stream.synchronize()
            samples[k].append((time.perf_counter_ns() - start) * 1e-3 / repeats)
    return {
        "samples_us": samples,
        "median_us": {k: statistics.median(s) for k, s in samples.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--seed", type=int, default=3511)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    data = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "triton": triton.__version__,
        "args": vars(args),
    }
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        mib = 256
        numel = mib * 2**18
        x = torch.randint(2**16, (numel,), device="cuda", dtype=torch.int32)
        out = {}
        launches = {}
        for bs in (512, 1024, 2048, 4096, 8192):
            for waves in (2, 4, 8):
                k = f"{bs}x{waves}"
                grid = (numel // bs,)
                y = torch.empty(grid, device="cuda", dtype=torch.int32)
                out[k] = (y, bs)
                launches[k] = lambda w=waves, b=bs, d=y, g=grid: _read[g](
                    x, d, b, num_warps=w
                )
        reads = compare(stream, launches, args.rounds, 4, args.seed)
        for y, bs in out.values():
            assert torch.equal(y, x.view(-1, bs).sum(dim=1, dtype=torch.int32))
        reads["MiB"] = mib
        reads["GBs"] = {
            k: mib * 2**20 / 1e3 / us for k, us in reads["median_us"].items()
        }
        data["read"] = reads
        data["GBs"] = max(reads["GBs"].values())
        launches = {}
        for n in (2048, 4096, 6144, 8192):
            a, b = [
                torch.randn(n, n, dtype=torch.bfloat16, device="cuda") for _ in range(2)
            ]
            c = torch.empty_like(a)
            launches[str(n)] = lambda a=a, b=b, c=c: torch.mm(a, b, out=c)
            launches[f"{n}T"] = lambda a=a, b=b.T, c=c: torch.mm(a, b, out=c)
        matmul = compare(stream, launches, args.rounds, 1, args.seed)
        matmul["TFLOPs"] = {
            k: 2 * int(k.rstrip("T")) ** 3 / 1e6 / us
            for k, us in matmul["median_us"].items()
        }
        data["matmul"] = matmul
        data["TFLOPs"] = max(matmul["TFLOPs"].values())
        print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
