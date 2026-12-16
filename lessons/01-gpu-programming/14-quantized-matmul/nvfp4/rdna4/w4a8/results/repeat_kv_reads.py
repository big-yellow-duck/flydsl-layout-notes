"""Compare KV-A read policies and prefill schedules in alternating capture order."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import benchmark as b
import torch
from previous import activation as previous
from previous import config as control
from vllm.model_executor.kernels.linear.nvfp4.rdna4 import config


def sample(kernel, layers, m, seed, reverse):
    n, k = 576, 7168
    torch.manual_seed(seed)
    x = [torch.randn(m, k, dtype=b.BF16, device="cuda") for _ in range(2)]
    old = control.select_schedule(m, n, k)
    split = control.overlap_rows(m, n, k)

    rows = config.overlap_rows(m, n, k)
    assert (not rows or sum(rows) == m) and (not split or sum(split) == m)

    def run(i, updated):
        layer = layers[i]
        a = x[i % 2]
        if updated:
            return kernel.apply_weights(layer, a)
        out = a.new_empty((m, n))
        w = layer.weight, layer.weight_scale, layer.weight_global_scale.reshape(1)
        if split:
            previous.overlap_prefill(a, *w, out, old, split)
        else:
            width, columns = control.select_activation(m, n, k)
            packed, scales = previous.quantize_or_dot(a, *w, out, width, columns)
            previous.packed_wmma(packed, w[0], w[1], w[2], scales, out, old)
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
        "width": config.select_activation(m, n, k)[0],
        "previous_width": control.select_activation(m, n, k)[0],
        "exact": True,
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
        help="Repeat the 961–1024 range and the 1408-row grid with new seeds",
    )
    args = parser.parse_args()
    n, k = 576, 7168
    # Keep the grid fixed so each size stays on the same card across runs.
    # fmt: off
    sizes = [
        224, 225, 240, 255, 256, 257, 287, 288, 289, 303, 304, 319, 320, 321, 352,
        384, 416, 447, 448, 449, 480, 511, 512, 513, 544, 576, 577, 608, 609, 640,
        672, 704, 736, 768, 800, 832, 864, 896, 928, 959, 960, 961, 968, 976, 984,
        992, 1000, 1008, 1016, 1023, 1024, 1025, 1056, 1088, 1089, 1120, 1152, 1153,
        1184, 1216, 1248, 1279, 1280, 1281, 1344, 1408, 1536, 1537, 1568, 1600, 1632,
        1664, 1695, 1696, 1697, 1712, 1728, 1744, 1760, 1791, 1792, 1793, 1856, 1920,
        2048, 2049, 2112, 2176, 2177, 2208, 2240, 2304, 2432, 2561, 2688, 2689, 2816,
        2817, 2880, 2944, 2945, 3072, 3073, 3200, 3328, 3456, 3584, 3841, 3968, 3984,
        4000, 4032, 4064, 4095, 4096, 4097, 4160, 4224, 4480, 4608, 5120, 5376, 5761,
        5824, 5888, 6016, 6656, 7168, 7553, 7616, 7680, 7808, 8065, 8192, 8193, 8196,
        9345, 9408, 9472, 11137, 11264, 12288,
    ]
    focus = {
        256, 320, 447, 448, 512, 576, 577, 960, 961, 1024, 1025, 1280, 1536, 1695,
        1696, 1792, 1793, 2048, 2049, 2176, 2304, 2688, 2816, 2944, 3072, 4096, 4224,
        4608, 8192, 8196,
    }
    # fmt: on
    seed = 682104
    if args.confirm:
        sizes = [
            961,
            968,
            976,
            984,
            992,
            1000,
            1008,
            1016,
            1023,
            1024,
            1344,
            1408,
            1472,
        ]
        focus = set(sizes)
        seed = 517441
    prefix = "confirm" if args.confirm else "stream"
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        (args.folder / f"{prefix}-{args.index}.jsonl").open("w") as f,
    ):
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        torch.manual_seed(seed)
        layers, _, _ = b.prepare(kernel, args.weights, n, k)
        for i, m in enumerate(sizes):
            rows = config.overlap_rows(m, n, k)
            if (
                rows == control.overlap_rows(m, n, k)
                and not config.stream_activation(
                    rows[0] if rows else m, n, k, chunk=bool(rows)
                )
                and config.select_activation(m, n, k)
                == control.select_activation(m, n, k)
            ):
                continue
            if m not in focus and i % 2 != args.index:
                continue
            trials = (
                4 if args.confirm or m in (1024, 4096, 8192) else 2 if m in focus else 1
            )
            for trial in range(trials):
                reverse = bool((args.index + i // 2 + trial) % 2)
                row = sample(kernel, layers, m, seed + m * 10 + trial, reverse)
                row["gpu"] = args.index
                print(json.dumps(row), file=f, flush=True)


if __name__ == "__main__":
    main()
