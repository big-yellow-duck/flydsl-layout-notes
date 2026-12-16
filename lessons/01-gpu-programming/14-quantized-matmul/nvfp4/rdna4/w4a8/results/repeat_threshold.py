"""Repeat the borderline catalog cases with fresh activations and new graph captures."""

import argparse
import json
from pathlib import Path

import benchmark as b
import torch
from repeat_short import measure

PROJECTIONS = ((5120, 6144), (7168, 5120))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--index", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    path = args.folder / f"threshold-{args.index}.jsonl"
    with torch.cuda.stream(torch.cuda.Stream()), path.open("w") as out:
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        for trial in range(6):
            for j, (n, k) in enumerate(PROJECTIONS):
                seed = 683297 + trial * 1000 + j * 100
                torch.manual_seed(seed)
                layers, cols, ref = b.prepare(kernel, args.weights, n, k)
                for m in (9, 12, 13, 16):
                    reverse = bool((j + trial + m + args.index) % 2)
                    row = measure(kernel, layers, cols, ref, m, n, k, seed + m, reverse)
                    row.update(gpu=args.index, trial=trial)
                    print(json.dumps(row), file=out, flush=True)
                del layers, cols, ref


if __name__ == "__main__":
    main()
