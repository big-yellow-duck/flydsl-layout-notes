"""Time the complete BF16 layer with both capture orders."""

import argparse
import json
from pathlib import Path

import benchmark as b
import torch
from pair_shapes import examples, models
from repeat_short import measure


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--index", type=int, required=True, choices=(0, 1))
    args = parser.parse_args()
    offset = 1600000
    gpu = args.index
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        (args.folder / f"pairs-{gpu}.jsonl").open("w") as out,
    ):
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        for j, (n, k) in enumerate(examples()):
            main_shape = (n, k) in models
            torch.manual_seed(532143 + j + offset)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            for m in range(9, 17) if main_shape else (9, 12, 16):
                for trial in range(4 if main_shape else 2):
                    reverse = bool((trial + gpu + j + m) % 2)
                    seed = offset + 534189 + 100 * m + trial + 1000 * j
                    row = measure(kernel, layers, cols, ref, m, n, k, seed, reverse)
                    assert row["exact"] and row["delta"] == 0
                    row.update(gpu=gpu, trial=trial)
                    print(json.dumps(row), file=out, flush=True)
            del layers, cols, ref


if __name__ == "__main__":
    main()
