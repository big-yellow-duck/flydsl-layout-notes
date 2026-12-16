"""Time Qwen QKVZ and BA with independent or shared BF16-to-E4M3 conversion."""

import argparse
import json
import random
from importlib.metadata import version
from pathlib import Path
from statistics import median

import benchmark as b
import torch
from vllm.model_executor.kernels.linear.nvfp4.rdna4.activation import quantize_or_dot
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import select_activation

K = 5120
WIDTHS = (16384, 96)


def compare(kernel, layers, m):
    seed = 494683 + m * 100
    torch.manual_seed(seed)
    rng = random.Random(seed)
    x = [torch.randn(m, K, dtype=b.BF16, device="cuda") for _ in range(2)]
    rotation = len(layers[0])
    width, columns = select_activation(m, WIDTHS[0], K)
    assert columns == 0 and select_activation(m, WIDTHS[1], K)[1] == 0
    configs = [b.select_schedule(m, n, K) for n in WIDTHS]

    def run(i, mode):
        a = x[i % 2]
        if mode == "independent":
            return tuple(kernel.apply_weights(group[i], a) for group in layers)
        out = tuple(a.new_empty((m, n)) for n in WIDTHS)
        left = layers[0][i]
        q, s = quantize_or_dot(
            a,
            left.weight,
            left.weight_scale,
            left.weight_global_scale.reshape(1),
            out[0],
            width,
            columns,
        )
        for j in (0, 1) if mode == "qkvz_first" else (1, 0):
            l = layers[j][i]
            b.packed_wmma(
                q,
                l.weight,
                l.weight_scale,
                l.weight_global_scale.reshape(1),
                s,
                out[j],
                configs[j],
            )
        return out

    graphs = {}
    modes = ["independent", "qkvz_first", "ba_first"]
    for mode in modes:
        for _ in range(3):
            run(0, mode)
        g = torch.cuda.CUDAGraph()
        g.capture_begin()
        for i in range(rotation):
            y = run(i, mode)
        g.capture_end()
        g.replay()
        if mode == "independent":
            reference = y
            assert all(t.isfinite().all() for t in y)
        else:
            assert all(torch.equal(a, b_) for a, b_ in zip(reference, y, strict=True))
        graphs[mode] = g
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = {c: [] for c in modes}
    repeats = 5 if m <= 256 else 1
    for r in range(16):
        rng.shuffle(modes)
        for c in modes:
            start.record()
            for _ in range(repeats):
                graphs[c].replay()
            end.record()
            end.synchronize()
            if r >= 3:
                times[c].append(start.elapsed_time(end) * 1000 / (rotation * repeats))
    print(m, {c: round(median(t), 2) for c, t in times.items()}, flush=True)
    return {
        "m": m,
        "seed": seed,
        "rotation": rotation,
        "repeats": repeats,
        "width": width,
        "times": times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        layers = [b.prepare(kernel, args.weights, n, K)[0] for n in WIDTHS]
        rows = [
            compare(kernel, layers, m)
            for m in [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
        ]
    args.output.write_text(
        json.dumps({"flydsl": version("flydsl"), "rows": rows}) + "\n"
    )


if __name__ == "__main__":
    main()
