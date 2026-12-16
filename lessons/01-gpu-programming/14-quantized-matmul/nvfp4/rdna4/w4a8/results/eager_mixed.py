"""Measure KV-A schedules outside graph capture, including host launch costs."""

import argparse
import json
import random
import time
from pathlib import Path

import benchmark as b
import torch
from previous.activation import overlap_prefill as previous
from previous.config import overlap_rows as old_rows
from vllm.model_executor.kernels.linear.nvfp4.rdna4.activation import overlap_prefill
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import (
    overlap_rows,
    select_schedule,
)


def measure(layers, m):
    n, k = 576, 7168
    plans = (old_rows(m, n, k), overlap_rows(m, n, k))
    assert all(plans)
    config = select_schedule(m, n, k)
    x = [torch.randn(m, k, dtype=b.BF16, device="cuda") for _ in range(2)]

    def run(i, plan):
        layer = layers[i]
        a = x[i % 2]
        out = a.new_empty((m, n))
        project = previous if plan is plans[0] else overlap_prefill
        project(
            a,
            layer.weight,
            layer.weight_scale,
            layer.weight_global_scale.reshape(1),
            out,
            config,
            plan,
        )
        return out

    assert torch.equal(run(0, plans[0]), run(0, plans[1]))
    times = [[], []]
    order = [0, 1]
    rng = random.Random(m)
    torch.cuda.synchronize()
    for trial in range(14):
        rng.shuffle(order)
        for variant in order:
            start = time.perf_counter()
            for i in range(len(layers)):
                run(i, plans[variant])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if trial >= 3:
                times[variant].append(elapsed * 1e6 / len(layers))
    return {"m": m, "rotation": len(layers), "previous": times[0], "after": times[1]}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        (args.folder / "eager.jsonl").open("w") as f,
    ):
        torch.manual_seed(914936)
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        layers, _, _ = b.prepare(kernel, args.weights, 576, 7168)
        for m in [2048, 4096, 6144, 8192, 12288, 16384, 32768]:
            print(json.dumps(measure(layers, m)), file=f, flush=True)


if __name__ == "__main__":
    main()
