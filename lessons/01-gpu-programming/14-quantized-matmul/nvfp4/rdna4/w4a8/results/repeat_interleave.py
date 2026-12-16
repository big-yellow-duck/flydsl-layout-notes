"""Alternate graph capture order for the workgroup split-K schedules."""

import argparse
import gzip
import json
from pathlib import Path

import benchmark as b
import torch
from catalog import HERE, PROJECTIONS, TOKENS
from compare import NvFp4GemmConfig, compare
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import (
    interleave_local_k,
    select_activation,
    select_schedule,
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--index", type=int, required=True, choices=(0, 1))
    args = parser.parse_args()
    initial = json.loads(
        gzip.decompress((HERE / "gfx1201-vllm-initial.json.gz").read_bytes())
    )
    draft = {
        (r["m"], r["n"], r["k"]): NvFp4GemmConfig(**r["config"])
        for r in initial["rows"]
    }
    path = args.folder / f"balanced-{args.index}.jsonl"
    with torch.cuda.stream(torch.cuda.Stream()), path.open("w") as out:
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        for j, (n, k) in enumerate(PROJECTIONS):
            sizes = [
                m
                for m in TOKENS
                if not select_activation(m, n, k)[1]
                and interleave_local_k(n, k, select_schedule(m, n, k))
            ]
            if not sizes:
                continue
            seed = 694683 + j
            torch.manual_seed(seed)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            for m in sizes:
                for trial in range(2):
                    reverse = bool((trial + args.index) % 2)
                    result = compare(
                        kernel,
                        layers,
                        cols,
                        ref,
                        seed + 100 * m + trial,
                        m,
                        n,
                        k,
                        draft[m, n, k],
                        activation=True,
                        refine=True,
                        retile=True,
                        reverse_tuned=reverse,
                        interleave=True,
                    )
                    result.update(gpu=args.index, trial=trial, reverse=reverse)
                    print(json.dumps(result), file=out, flush=True)
            del layers, cols, ref
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
