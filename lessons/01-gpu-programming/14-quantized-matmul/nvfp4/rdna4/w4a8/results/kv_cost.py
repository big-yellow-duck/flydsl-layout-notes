"""Measure standalone conversion, prepared WMMA and full KV-A or wide M=64 graphs."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import benchmark as b
import torch
from catalog import PROJECTIONS
from vllm.model_executor.kernels.linear.nvfp4.rdna4.activation import quantize_or_dot
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import select_activation


def measure(m, n, k, seed, kernel, layers, *, wide=False):
    rng = random.Random(n + k if wide else seed)
    if not wide:
        torch.manual_seed(seed)
    cfg = b.select_schedule(m, n, k)
    x = [torch.randn(m, k, device="cuda", dtype=b.BF16) for _ in range(2)]
    pre = [b.ops.scaled_fp8_quant(a, use_per_token_if_dynamic=True) for a in x]
    width, columns = select_activation(m, n, k)
    assert columns == 0
    count = 0
    if wide:
        from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import (
            activation_counter_count,
        )

        count = activation_counter_count(cfg, m, n, k, width)

    def invoke(i, mode):
        l = layers[i]
        if mode == "layer":
            return kernel.apply_weights(l, x[i % 2])
        dst = torch.empty((m, n), dtype=b.BF16, device="cuda")
        args = (l.weight, l.weight_scale, l.weight_global_scale.reshape(1))
        if mode in ("convert", "convert_alone"):
            if count and mode == "convert":
                counters = dst.new_empty(count, dtype=torch.int32)
                return quantize_or_dot(x[i % 2], *args, dst, width, 0, counters)
            return quantize_or_dot(x[i % 2], *args, dst, width, 0)
        q, s = pre[i % 2]
        b.packed_wmma(q, *args, s.flatten(), dst, cfg)
        return dst

    graphs = {}
    modes = ["layer", "convert", "core"]
    if count:
        modes.append("convert_alone")
    for mode in modes:
        for _ in range(1 if wide else 3):
            invoke(0, mode)
        g = torch.cuda.CUDAGraph()
        g.capture_begin()
        for i in range(len(layers)):
            y = invoke(i, mode)
        g.capture_end()
        g.replay()
        if mode == "layer":
            expected = y.clone()
            assert expected.isfinite().all()
        elif mode in ("convert", "convert_alone"):
            assert torch.equal(y[0].view(torch.uint8), pre[-1][0].view(torch.uint8))
            assert torch.equal(y[1], pre[-1][1].flatten())
        else:
            assert torch.equal(y, expected)
        graphs[mode] = g
    times = {mode: [] for mode in graphs}
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    order = list(times)
    repeats = 3 if m <= 128 else 1
    for r in range(16):
        rng.shuffle(order)
        for c in order:
            start.record()
            for _ in range(repeats):
                graphs[c].replay()
            end.record()
            end.synchronize()
            if r >= 3:
                times[c].append(start.elapsed_time(end) * 1000 / len(layers) / repeats)
    print(m, n, k, {s: round(median(v), 2) for s, v in times.items()}, flush=True)
    return {
        "m": m,
        "n": n,
        "k": k,
        "rotation": len(layers),
        **({"zeros": count} if wide else {"seed": seed}),
        "times": times,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--wide", action="store_true", help="Profile the wide projections at M=64"
    )
    args = parser.parse_args()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        with args.output.open("w") as f:
            if args.wide:
                for index, (n, k) in enumerate(PROJECTIONS):
                    if n <= 1024:
                        continue
                    seed = 494683 + index
                    torch.manual_seed(seed)
                    layers, _, _ = b.prepare(kernel, args.weights, n, k)
                    row = measure(64, n, k, seed, kernel, layers, wide=True)
                    print(json.dumps(row), file=f, flush=True)
                    del layers
            else:
                n, k = 576, 7168
                seed = 494683 + list(PROJECTIONS).index((n, k))
                torch.manual_seed(seed)
                layers, cols, ref = b.prepare(kernel, args.weights, n, k)
                for m in [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]:
                    row = measure(m, n, k, seed + m * 100, kernel, layers)
                    print(json.dumps(row), file=f, flush=True)
