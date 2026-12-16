"""Measure the unmodified draft vLLM selector on the RDNA 3 model catalog."""

import argparse
import copy
import json
import random
import statistics
import struct
from dataclasses import asdict
from pathlib import Path

import torch
from catalog import PARTS, PROJECTIONS, TOKENS
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import select_schedule
from vllm.model_executor.kernels.linear.nvfp4.rdna4.wmma import packed_wmma
from vllm.model_executor.kernels.linear.nvfp4.rdna4_flydsl import (
    Rdna4FlydslNvFp4LinearKernel,
)

FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16


def weights(folder, n, k):
    if (n, k) not in PARTS:
        w = torch.randint(256, (n, k // 2), dtype=torch.uint8, device="cuda")
        s = torch.randint(48, 66, (n, k // 16), dtype=torch.uint8, device="cuda")
        return w, s.view(FP8), 0.125
    parts = PARTS[n, k]

    def read(suffix, width):
        pieces = []
        for part in parts:
            path = folder / f"{part}.{suffix}"
            pieces.append(
                torch.from_file(
                    str(path), size=path.stat().st_size, dtype=torch.uint8
                ).reshape(-1, width)
            )
        return torch.cat(pieces).reshape(n, width).cuda()

    (divisor,) = {
        struct.unpack("<f", (folder / f"{p}.weight_global_scale").read_bytes())[0]
        for p in parts
    }
    return (
        read("weight_packed", k // 2),
        read("weight_scale", k // 16).view(FP8),
        1 / divisor,
    )


def indices(size):
    return torch.linspace(0, size - 1, min(32, size), device="cuda").round().long()


def prepare(kernel, folder, n, k):
    w, s, factor = weights(folder, n, k)
    cols = indices(n)
    sample = w[cols]
    codes = torch.stack([sample & 15, sample >> 4], -1).flatten(1)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    decoded = lut[(codes & 7).long()] * torch.where(codes < 8, 1.0, -1.0)
    ref = (
        decoded
        * s.view(torch.uint8)[cols].view(FP8).float().repeat_interleave(16, 1)
        * factor
    )
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(s, requires_grad=False)
    layer.weight_global_scale = torch.tensor(factor, device="cuda")
    kernel.process_weights_after_loading(layer)
    footprint = n * k * 9 // 16
    count = 2 * ((64 * 1024**2 + footprint - 1) // footprint)
    return [layer] + [copy.deepcopy(layer) for _ in range(count - 1)], cols, ref


def measure(kernel, layers, cols, ref, m, n, k, seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    cfg = select_schedule(m, n, k)
    x = [torch.randn(m, k, device="cuda", dtype=BF16) for _ in range(2)]
    qs = [ops.scaled_fp8_quant(a, use_per_token_if_dynamic=True) for a in x]
    out = torch.empty(m, n, device="cuda", dtype=BF16)

    def run(mode, i):
        l = layers[i]
        if mode == "layer":
            return kernel.apply_weights(l, x[i % 2])
        a, s = qs[i % 2]
        packed_wmma(
            a,
            l.weight,
            l.weight_scale,
            l.weight_global_scale.reshape(1),
            s.flatten(),
            out,
            cfg,
        )
        return out

    graphs = {}
    results = {}
    order = ["core", "layer"]
    for mode in order:
        for _ in range(3):
            run(mode, 0)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            for i in range(len(layers)):
                y = run(mode, i)
        graphs[mode] = g
        results[mode] = y
        g.replay()
    assert torch.equal(results["core"], results["layer"]) and torch.isfinite(out).all()
    rows = indices(m)
    a, s = qs[1]
    expected = (a.view(torch.uint8)[rows].view(FP8).float() @ ref.T) * s.reshape(m, 1)[
        rows
    ]
    actual = out[rows[:, None], cols].float()
    error = ((actual - expected).norm() / expected.norm().clamp_min(1e-20)).item()
    assert error < 0.005, (m, n, k, error)
    times = {mode: [] for mode in order}
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    repeats = 3 if m <= 128 else 1
    for r in range(16):
        rng.shuffle(order)
        for mode in order:
            g = graphs[mode]
            start.record()
            for _ in range(repeats):
                g.replay()
            end.record()
            end.synchronize()
            if r >= 3:
                times[mode].append(
                    start.elapsed_time(end) * 1000 / (repeats * len(layers))
                )
    print(
        m,
        n,
        k,
        len(layers),
        *[round(statistics.median(times[i]), 3) for i in ("core", "layer")],
        round(error, 5),
        flush=True,
    )
    return dict(
        m=m,
        n=n,
        k=k,
        seed=seed,
        config=asdict(cfg),
        rotation=len(layers),
        relative_l2=error,
        **times,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    args = parser.parse_args()
    path = args.folder / f"bench-{args.index}.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            done.add((row["m"], row["n"], row["k"]))
    kernel = Rdna4FlydslNvFp4LinearKernel(NvFp4LinearLayerConfig(use_a16=True))
    with torch.cuda.stream(torch.cuda.Stream()), path.open("a") as f:
        for j, (n, k) in enumerate(PROJECTIONS):
            if j % args.total != args.index:
                continue
            ms = [m for m in TOKENS if (m, n, k) not in done]
            if not ms:
                continue
            seed = 494683 + j
            torch.manual_seed(seed)
            layers, cols, ref = prepare(kernel, args.folder, n, k)
            for m in ms:
                row = measure(kernel, layers, cols, ref, m, n, k, seed + 100 * m)
                print(json.dumps(dict(row, shard=args.index)), file=f, flush=True)
            del layers, cols, ref
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
