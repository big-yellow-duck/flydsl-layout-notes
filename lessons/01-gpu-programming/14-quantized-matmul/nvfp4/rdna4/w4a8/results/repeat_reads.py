"""Compare layer kernels with two weight rotations and matched inputs."""

import argparse
import copy
import json
from pathlib import Path

import torch
from read_shapes import cases
from repeat_cache import b, measure


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, choices=(0, 1), required=True)
    parser.add_argument("--lds-words", action="store_true")
    parser.add_argument("--fragment", action="store_true")
    parser.add_argument("--halves", action="store_true")
    parser.add_argument("--dot-stream", action="store_true")
    parser.add_argument(
        "--confirm-dot",
        action="store_true",
        help="Repeat dot trials at 1 and 2 GiB with new seeds",
    )
    parser.add_argument("--confirm-words", action="store_true")
    parser.add_argument("--tall", action="store_true")
    args = parser.parse_args()
    confirm = args.confirm_dot or args.confirm_words
    shapes = cases
    if args.lds_words or args.confirm_words:
        from word_shapes import cases as shapes
    if args.tall:
        from tall_shapes import cases as shapes
    if args.fragment:
        from fragment_shapes import cases as shapes
    if args.halves:
        from halves_shapes import cases as shapes
    if args.dot_stream or args.confirm_dot:
        from dot_shapes import cases as shapes
    gpu = args.index
    args.output.mkdir(parents=True, exist_ok=True)
    kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        (args.output / f"pairs-{gpu}.jsonl").open("w") as file,
    ):
        for j, (n, k, ms) in enumerate(shapes()):
            if confirm:
                if args.confirm_words:
                    from word_shapes import confirm_cases
                else:
                    from dot_shapes import confirm_cases

                ms = confirm_cases(n, k, ms)
                if not ms:
                    continue
            torch.manual_seed(945021 + 2 * j if confirm else 859245 + j)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            size = n * k * 9 // 16
            count = 2 * ((512 * 1024**2 + size - 1) // size)
            if confirm:
                layers.extend(
                    copy.deepcopy(layers[0]) for _ in range(count - len(layers))
                )
                count *= 2
            long = layers + [
                copy.deepcopy(layers[0]) for _ in range(count - len(layers))
            ]
            for m in ms:
                reverse = bool((gpu + j + m) % 2) != confirm
                seed = (1523751 if confirm else 138591) + j * 10000 + m
                r = measure(
                    kernel, layers, cols, ref, seed, m, n, k, reverse, warmup=12
                )
                r["large"] = measure(
                    kernel, long, cols, ref, seed, m, n, k, not reverse, warmup=6
                )
                r["large"]["gpu"] = gpu
                print(json.dumps(dict(r, gpu=gpu)), file=file, flush=True)
            del layers, long, cols, ref
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
