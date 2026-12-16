"""Compare deployed KV-A schedules on the full weight rotation."""

import argparse
import gc
import json
import random
from dataclasses import replace
from pathlib import Path
from statistics import median

import benchmark as b
import torch
from previous import activation as previous
from previous import config as control
from previous.wmma import packed_wmma
from vllm.model_executor.kernels.linear.nvfp4.rdna4.activation import overlap_prefill
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import overlap_rows


def sample(kernel, layers, m, seed, reverse, cache=False):
    n, k = 576, 7168
    torch.manual_seed(seed)
    x = [torch.randn(m, k, dtype=b.BF16, device="cuda") for _ in range(2)]
    old = control.select_schedule(m, n, k)
    split = control.overlap_rows(m, n, k)

    # Recreate the two exploratory splits below the final threshold.
    rows = overlap_rows(m, n, k)
    rejected = m in (1665, 1673)
    if rejected:
        rows = (896, m - 896)
    assert rows and sum(rows) == m
    candidate = replace(old, right_cache_modifier=0) if cache else old

    def run(i, updated):
        layer = layers[i]
        a = x[i % 2]
        if not rejected and updated != cache:
            return kernel.apply_weights(layer, a)
        out = a.new_empty((m, n))
        w = layer.weight, layer.weight_scale, layer.weight_global_scale.reshape(1)
        if cache or updated:
            overlap_prefill(a, *w, out, candidate if updated else old, rows)
        elif split:
            previous.overlap_prefill(a, *w, out, old, split)
        else:
            q, s = previous.quantize_or_dot(a, *w, out, 16, 0)
            packed_wmma(q, *w, s, out, old)
        return out

    order = [1, 0] if reverse else [0, 1]
    graphs, outputs, peaks = {}, {}, [0, 0]
    for case in order:
        run(0, case)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        initial = torch.cuda.memory_allocated()
        run(0, case)
        peaks[case] = torch.cuda.max_memory_allocated() - initial
        g = torch.cuda.CUDAGraph()
        g.capture_begin()
        for i in range(len(layers)):
            y = run(i, case)
        g.capture_end()
        g.replay()
        outputs[case] = y
        graphs[case] = g
    assert torch.isfinite(outputs[0]).all() and torch.equal(outputs[0], outputs[1])
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = [[], []]
    rng = random.Random(seed)
    for step in range(14):
        rng.shuffle(order)
        for case in order:
            start.record()
            graphs[case].replay()
            end.record()
            end.synchronize()
            if step >= 3:
                times[case].append(start.elapsed_time(end) * 1000 / len(layers))
    print(m, reverse, *map(median, times), flush=True)
    return {
        "m": m,
        "n": n,
        "k": k,
        "seed": seed,
        "rows": rows,
        "reverse": reverse,
        "rotation": len(layers),
        "peak_bytes": peaks,
        "previous": times[0],
        "after": times[1],
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--index", type=int, required=True, choices=(0, 1))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--boundary", action="store_true")
    group.add_argument("--cache", action="store_true")
    args = parser.parse_args()
    if args.boundary:
        name, sizes = "boundary", (1665, 1673, 1696, 1728, 1760, 1792, 1793)
    elif args.cache:
        name, sizes = "cache", (1665, 1673, 2048, 4096, 8192)
    else:
        name, sizes = "chunks", (2048, 4096, 8192)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        (args.folder / f"{name}-{args.index}.jsonl").open("w") as f,
    ):
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        torch.manual_seed(494683)
        layers, _, _ = b.prepare(kernel, args.weights, 576, 7168)
        for m in sizes:
            for trial in range(6):
                row = sample(
                    kernel,
                    layers,
                    m,
                    (61793 if name == "chunks" else 96431) + m * 100 + trial,
                    bool((trial + args.index) % 2),
                    cache=args.cache,
                )
                print(json.dumps(row), file=f, flush=True)
        if args.index == 1 and name == "chunks":
            for i, m in enumerate(
                (
                    1665,
                    1673,
                    1741,
                    1792,
                    1891,
                    1965,
                    2049,
                    2199,
                    2301,
                    2454,
                    2543,
                    2669,
                    2746,
                    2825,
                    3081,
                    3240,
                    3595,
                    3912,
                    3968,
                    3969,
                    4120,
                    4459,
                    4637,
                    5037,
                    5271,
                    5375,
                    5376,
                    5377,
                    5611,
                    6657,
                    7612,
                    8193,
                    8447,
                    8448,
                    8449,
                    10337,
                    12289,
                    16384,
                    24576,
                    32768,
                )
            ):
                gc.collect()
                row = sample(kernel, layers, m, 61793 + m * 100, bool(i % 2))
                print(json.dumps(row), file=f, flush=True)


if __name__ == "__main__":
    main()
