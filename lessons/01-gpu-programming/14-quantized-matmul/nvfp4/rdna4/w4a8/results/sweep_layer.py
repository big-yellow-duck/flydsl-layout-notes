"""Refresh the 399-case BF16 layer catalog on a single selector revision."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median

import benchmark as b
import torch
from catalog import PROJECTIONS, TOKENS
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import (
    overlap_rows,
    select_activation,
    select_schedule,
)


def measure(kernel, layers, cols, ref, seed, m, n, k, *, warmup=3):
    torch.manual_seed(seed)
    inputs = [torch.randn(m, k, device="cuda", dtype=b.BF16) for _ in range(2)]
    for i in range(3):
        kernel.apply_weights(layers[0], inputs[i % 2])
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        for i, layer in enumerate(layers):
            out = kernel.apply_weights(layer, inputs[i % 2])
    g.replay()
    assert torch.isfinite(out).all()
    q, scale = b.ops.scaled_fp8_quant(inputs[-1], use_per_token_if_dynamic=True)
    rows = b.indices(m)
    expected = (q.view(torch.uint8)[rows].view(b.FP8).float() @ ref.T) * scale.reshape(
        m, 1
    )[rows]
    actual = out[rows[:, None], cols].float()
    error = ((actual - expected).norm() / expected.norm().clamp_min(1e-20)).item()
    assert error < 0.005, (m, n, k, error)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = []
    replays = 3 if m <= 128 else 1
    for i in range(warmup + 13):
        start.record()
        for _ in range(replays):
            g.replay()
        end.record()
        end.synchronize()
        if i >= warmup:
            times.append(start.elapsed_time(end) * 1000 / (replays * len(layers)))
    activation = select_activation(m, n, k)
    config = select_schedule(m, n, k, bf16_conversion=activation is not None)
    return {
        "m": m,
        "n": n,
        "k": k,
        "seed": seed,
        "rotation": len(layers),
        "relative_l2": error,
        "activation": activation,
        "overlap": overlap_rows(m, n, k),
        "schedule": None if activation and activation[1] else asdict(config),
        "times": times,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, required=True, choices=(0, 1))
    parser.add_argument(
        "--warm-small",
        action="store_true",
        help="Retest the first projection per GPU through M=16 with 32 warmups.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    name = "warm" if args.warm_small else "layer"
    output = args.output / f"{name}-{args.index}.jsonl"
    done = set()
    if output.exists():
        for line in output.read_text().splitlines():
            r = json.loads(line)
            done.add((r["m"], r["n"], r["k"]))
    kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
    with torch.cuda.stream(torch.cuda.Stream()), output.open("a") as f:
        for j, (n, k) in enumerate(PROJECTIONS):
            if j % 2 != args.index:
                continue
            ms = [m for m in TOKENS if (m, n, k) not in done]
            if args.warm_small:
                if j >= 2:
                    continue
                ms = [m for m in ms if m <= 16]
            if not ms:
                continue
            seed = 494683 + j
            torch.manual_seed(seed)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            for m in ms:
                row = measure(
                    kernel,
                    layers,
                    cols,
                    ref,
                    seed + 100 * m,
                    m,
                    n,
                    k,
                    warmup=32 if args.warm_small else 3,
                )
                print(m, n, k, median(row["times"]), row["relative_l2"], flush=True)
                print(json.dumps(dict(row, shard=args.index)), file=f, flush=True)
            del layers, cols, ref
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
