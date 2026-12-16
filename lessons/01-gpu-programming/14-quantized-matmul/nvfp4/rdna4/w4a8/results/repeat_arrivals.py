"""Compare whole BF16 layers under reversed graph capture order on two GPUs."""

import argparse
import json
from pathlib import Path

import benchmark as b
import repeat_hints
import repeat_short
import torch
from arrival_shapes import SPLITS, dots, splits


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, required=True, choices=(0, 1))
    args = parser.parse_args()
    gpu = args.index
    kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        (args.output / f"pairs-{gpu}.jsonl").open("w") as file,
    ):
        for j, (n, k, c, ms) in enumerate([*splits(), *dots()]):
            torch.manual_seed(392634 + j)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            repeat = 4 if (n, k) == (96, 5120) else 2 if (n, k) in SPLITS else 1
            for m in ms:
                for trial in range(repeat):
                    reverse = bool((gpu + j + m + trial) % 2)
                    seed = 751138 + 10000 * j + 100 * m + trial
                    measure = repeat_short.measure if c else repeat_hints.measure
                    r = measure(kernel, layers, cols, ref, m, n, k, seed, reverse)
                    assert r["config"] == r["previous"]
                    if c:
                        assert (
                            r["exact"] and not r["delta"] and r["config"][:2] == (16, c)
                        )
                    print(
                        json.dumps(dict(r, gpu=gpu, trial=trial, columns=c)),
                        file=file,
                        flush=True,
                    )
            del layers, cols, ref


if __name__ == "__main__":
    main()
