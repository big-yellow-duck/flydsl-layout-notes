"""Alternate graph capture order for the two-way striped M=64 projections."""

import argparse
import gzip
import json
from pathlib import Path

import benchmark as b
import torch
from catalog import HERE, PROJECTIONS
from compare import NvFp4GemmConfig, compare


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
        (r["n"], r["k"]): NvFp4GemmConfig(**r["config"])
        for r in initial["rows"]
        if r["m"] == 64
    }
    path = args.folder / f"repeat-{args.index}.jsonl"
    with torch.cuda.stream(torch.cuda.Stream()), path.open("w") as out:
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        for j, (n, k) in enumerate(PROJECTIONS):
            cfg = b.select_schedule(64, n, k)
            if cfg.group_tile_m != 64 or cfg.split_k != 2:
                continue
            seed = 494683 + j
            torch.manual_seed(seed)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            for trial in range(6):
                reverse = bool((trial + args.index) % 2)
                result = compare(
                    kernel,
                    layers,
                    cols,
                    ref,
                    seed + 6400 + trial,
                    64,
                    n,
                    k,
                    draft[n, k],
                    activation=True,
                    refine=True,
                    retile=True,
                    reverse_tuned=reverse,
                )
                result.update(gpu=args.index, trial=trial, reverse=reverse)
                print(json.dumps(result), file=out, flush=True)
            del layers, cols, ref
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
