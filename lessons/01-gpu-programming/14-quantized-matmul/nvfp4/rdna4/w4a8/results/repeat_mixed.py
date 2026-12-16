"""Compare KV-A mixed workgroups with alternating graph capture order."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import benchmark as b
import torch
from previous import activation as previous
from previous import config as control
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import overlap_rows


def sample(kernel, layers, m, seed, reverse):
    n, k = 576, 7168
    torch.manual_seed(seed)
    x = [torch.randn(m, k, dtype=b.BF16, device="cuda") for _ in range(2)]
    old = control.select_schedule(m, n, k)
    split = control.overlap_rows(m, n, k)

    rows = overlap_rows(m, n, k)
    assert split and sum(rows) == m

    def run(i, updated):
        layer = layers[i]
        a = x[i % 2]
        if updated:
            return kernel.apply_weights(layer, a)
        out = a.new_empty((m, n))
        w = layer.weight, layer.weight_scale, layer.weight_global_scale.reshape(1)
        previous.overlap_prefill(a, *w, out, old, split)
        return out

    order = [1, 0] if reverse else [0, 1]
    graphs, outputs, peaks = {}, {}, [0, 0]
    for case in order:
        run(0, case)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        initial = torch.cuda.memory_allocated()
        run(0, case)
        peaks[case] = torch.cuda.max_memory_allocated() - initial
        g = torch.cuda.CUDAGraph()
        g.capture_begin()
        for i in range(len(layers)):
            y = run(i, case)
        g.capture_end()
        g.replay()
        outputs[case] = y
        graphs[case] = g
    assert torch.isfinite(outputs[0]).all() and torch.equal(outputs[0], outputs[1])
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = [[], []]
    rng = random.Random(seed)
    for step in range(14):
        rng.shuffle(order)
        for case in order:
            start.record()
            graphs[case].replay()
            end.record()
            end.synchronize()
            if step >= 3:
                times[case].append(start.elapsed_time(end) * 1000 / len(layers))
    print(m, reverse, *map(median, times), flush=True)
    return {
        "m": m,
        "n": n,
        "k": k,
        "seed": seed,
        "rows": rows,
        "previous_rows": split,
        "reverse": reverse,
        "rotation": len(layers),
        "peak_bytes": peaks,
        "previous": times[0],
        "after": times[1],
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--index", type=int, required=True, choices=(0, 1))
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Recheck four workspace sizes with six new inputs each",
    )
    args = parser.parse_args()
    n, k = 576, 7168
    sizes = [
        1696,
        1792,
        1793,
        1919,
        1920,
        1921,
        2047,
        2048,
        2049,
        2176,
        2304,
        2432,
        2433,
        2497,
        2559,
        2560,
        2561,
        2687,
        2688,
        2689,
        2753,
        2815,
        2816,
        2817,
        2944,
        2945,
        3009,
        3071,
        3072,
        3073,
        3137,
        3199,
        3200,
        3201,
        3328,
        3456,
        3584,
        3585,
        3649,
        3711,
        3712,
        3713,
        3840,
        3968,
        3969,
        4033,
        4095,
        4096,
        4097,
        4224,
        4352,
        4480,
        4608,
        4736,
        4864,
        4992,
        5120,
        5248,
        5376,
        5504,
        5632,
        5760,
        5888,
        6016,
        6144,
        6272,
        6400,
        6528,
        6656,
        6784,
        6912,
        7040,
        7168,
        7296,
        7424,
        7552,
        7680,
        7808,
        7936,
        8064,
        8191,
        8192,
        8193,
        8196,
        9216,
        10240,
        12288,
        16384,
        32768,
    ]
    focus = {
        1793,
        1920,
        1921,
        2047,
        2048,
        2433,
        2560,
        2688,
        2689,
        2753,
        2815,
        2816,
        2945,
        3072,
        3073,
        3137,
        3200,
        3585,
        3649,
        3712,
        3969,
        4033,
        4095,
        4096,
        4097,
        6144,
        8192,
        8196,
        12288,
        16384,
    }
    if args.confirm:
        sizes = [4096, 4608, 8192, 8193]
        focus = set(sizes)
    seed = 314206 if args.confirm else 823948
    prefix = "confirm" if args.confirm else "mixed"
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        (args.folder / f"{prefix}-{args.index}.jsonl").open("w") as f,
    ):
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        torch.manual_seed(seed)
        layers, _, _ = b.prepare(kernel, args.weights, n, k)
        for i, m in enumerate(sizes):
            if m not in focus and i % 2 != args.index:
                continue
            trials = 6 if args.confirm else 2 if m in focus else 1
            for trial in range(trials):
                reverse = bool((args.index + i // 2 + trial) % 2)
                row = sample(kernel, layers, m, seed + m * 10 + trial, reverse)
                row["gpu"] = args.index
                print(json.dumps(row), file=f, flush=True)


if __name__ == "__main__":
    main()
