"""Compare the NVFP4 prefill schedules with two inputs and with rotating inputs."""

import argparse
import json
from pathlib import Path

import torch
from pipeline_shapes import cases, rotation
from repeat_cache import b, config, measure, old


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, required=True, choices=(0, 1))
    args = parser.parse_args()
    gpu = args.index
    args.output.mkdir(parents=True, exist_ok=True)
    kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        (args.output / f"pairs-{gpu}.jsonl").open("w") as file,
    ):
        for j, (n, k, ms) in enumerate(cases()):
            torch.manual_seed(672017 + j)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            for m in ms:
                for fresh in (False, True):
                    count = rotation(m, k, len(layers)) if fresh else 2
                    reverse = bool((gpu + j + m + fresh) % 2)
                    seed = 826531 + j * 100000 + m * 2 + fresh
                    r = measure(
                        kernel,
                        layers,
                        cols,
                        ref,
                        seed,
                        m,
                        n,
                        k,
                        reverse,
                        input_count=count,
                    )
                    r.update(
                        gpu=gpu,
                        inputs=count,
                        fresh=fresh,
                        chunks=config.overlap_rows(m, n, k),
                        previous_chunks=old.overlap_rows(m, n, k),
                    )
                    r.update(
                        previous_activation=old.select_activation(m, n, k),
                        stream=not r["activation"][1]
                        and config.stream_activation(m, n, k),
                        previous_stream=not r["activation"][1]
                        and old.stream_activation(m, n, k),
                    )
                    print(json.dumps(r), file=file, flush=True)
            del layers, cols, ref
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
