"""Replay the previous and current selectors on the same BF16 inputs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import benchmark as b
import repeat_hints
import repeat_short
import torch
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import select_schedule
from wave_shapes import cases, neighbors, primary, tile


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, required=True, choices=(0, 1))
    parser.add_argument("--spread", action="store_true", help="Measure eight-row tiles")
    args = parser.parse_args()
    gpu = args.index
    grid = defaultdict(list)
    if args.spread:
        tag, offset, measure = "spread", 1713292, repeat_short.measure
        for n, k in neighbors():
            grid[n, k] = range(5, 9)
    else:
        tag, offset, measure = "drain", 713292, repeat_hints.measure
        for m, n, k in cases():
            assert tile(select_schedule(m, n, k), n, k)
            grid[n, k].append(m)
    kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        (args.output / f"{tag}-{gpu}.jsonl").open("w") as file,
    ):
        for j, ((n, k), sizes) in enumerate(grid.items()):
            torch.manual_seed(271302 + j)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            for m in sizes:
                main_shape = primary(n, k) if args.spread else (n, k) == (6144, 4096)
                for trial in range(4 if main_shape else 1):
                    reverse = bool((gpu + j + m + trial) % 2)
                    seed = offset + 10000 * j + 10 * m + trial
                    r = measure(kernel, layers, cols, ref, m, n, k, seed, reverse)
                    assert r["config"] == r["previous"]
                    if args.spread:
                        assert r["exact"] and not r["delta"]
                    print(
                        json.dumps(dict(r, gpu=gpu, trial=trial)), file=file, flush=True
                    )
            del layers, ref, cols


if __name__ == "__main__":
    main()
