"""Time both selectors at the boundaries of the 64- or 80-row WMMA changes."""

import argparse
import json
from pathlib import Path

import torch
from panel_shapes import cases
from repeat_cache import b, measure


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--band", action="store_true")
    mode.add_argument("--fence", action="store_true")
    mode.add_argument("--fused", action="store_true")
    mode.add_argument("--peaks", action="store_true")
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, required=True, choices=(0, 1))
    args = parser.parse_args()
    gpu = args.index
    shapes = cases
    if args.band:
        from band_shapes import cases as shapes
    if args.fence:
        from fence_shapes import cases as shapes
    if args.fused:
        from fused_shapes import cases as shapes
    if args.peaks:
        from peak_shapes import cases as shapes
    args.output.mkdir(parents=True, exist_ok=True)
    kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        (args.output / f"pairs-{gpu}.jsonl").open("w") as file,
    ):
        for j, (n, k, ms) in enumerate(shapes()):
            torch.manual_seed(937247 + j)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            for m in ms:
                reverse = bool((gpu + j + m) % 2)
                r = measure(
                    kernel, layers, cols, ref, 617451 + j * 10000 + m, m, n, k, reverse
                )
                if args.fence or args.fused or args.peaks:
                    assert r["schedule"] == r["previous"]
                print(json.dumps(dict(r, gpu=gpu)), file=file, flush=True)
            del layers, cols, ref
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
