"""Replay the two row-wave schedules on both GPUs, reversing capture order."""

import argparse
import gzip
import json
import random
from dataclasses import asdict
from pathlib import Path

import benchmark as b
import torch
from catalog import HERE, PROJECTIONS
from compare import compare
from previous.activation import quantize_or_dot
from previous.config import select_activation
from previous.config import select_schedule as old_schedule
from previous.wmma import packed_wmma
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import (
    NvFp4GemmConfig,
    select_schedule,
)

# Include every row count of the affected catalog projection and check
# the edges of each dispatch region with independent random inputs.
CASES = [(7168, 5120, range(33, 65))] + [
    (n, k, (33, 47, 56, 64))
    for n, k in (
        (4160, 2048),
        (4544, 2048),
        (4160, 2304),
        (4160, 5632),
        (4480, 4096),
        (4608, 3072),
        (4864, 5120),
        (5120, 2304),
        (5120, 3840),
        (5120, 5632),
        (6208, 2048),
        (6208, 7168),
        (6400, 4096),
        (6656, 5120),
        (7040, 5120),
        (7168, 2048),
        (7168, 7168),
        (6208, 9216),
        (6656, 12288),
        (7168, 14336),
        (7168, 16384),
    )
]


def measure(kernel, layers, cols, ref, m, n, k, seed, reverse):
    before = old_schedule(m, n, k)
    after = select_schedule(m, n, k)
    assert asdict(before) != asdict(after)
    width, columns = select_activation(m, n, k)
    assert not columns and before.split_k == 1 and after.workgroup_split_k == 2
    torch.manual_seed(seed)
    x = [torch.randn(m, k, device="cuda", dtype=b.BF16) for _ in range(2)]

    def invoke(current, i):
        layer = layers[i]
        a = x[i % 2]
        if current:
            return kernel.apply_weights(layer, a)
        out = a.new_empty((m, n))
        args = (layer.weight, layer.weight_scale, layer.weight_global_scale.reshape(1))
        q, scale = quantize_or_dot(a, *args, out, width, 0)
        packed_wmma(q, *args, scale, out, before)
        return out

    graphs = {}
    results = {}
    for current in (reverse, not reverse):
        invoke(current, 0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for i in range(len(layers)):
                y = invoke(current, i)
        graph.replay()
        results[current] = y
        graphs[current] = graph

    q, scale = b.ops.scaled_fp8_quant(x[1], use_per_token_if_dynamic=True)
    expected = (q.float() @ ref.T) * scale.reshape(m, 1)
    errors = []
    for current in (False, True):
        err = (
            (results[current][:, cols].float() - expected).norm() / expected.norm()
        ).item()
        assert err < 0.005
        errors.append(err)
    # Use the former K128 schedule with the same two contiguous K
    # partitions. Check every element, even when the control used one.
    reference = old_schedule(64, 7168, 5120)
    layer = layers[-1]
    dest = torch.empty_like(results[True])
    args = (layer.weight, layer.weight_scale, layer.weight_global_scale.reshape(1))
    fp8, scales = quantize_or_dot(x[1], *args, dest, width, 0)
    packed_wmma(fp8, *args, scales.flatten(), dest, reference)
    assert torch.equal(dest, results[True]), (m, n, k)
    if before.workgroup_split_k == 2:
        assert torch.equal(results[False], results[True])
    rng = random.Random(seed)
    timers = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = [[], []]
    order = [False, True]
    for r in range(16):
        rng.shuffle(order)
        for current in order:
            timers[0].record()
            graphs[current].replay()
            timers[1].record()
            timers[1].synchronize()
            if r >= 3:
                times[current].append(
                    timers[0].elapsed_time(timers[1]) * 1000 / len(layers)
                )
    return {
        "m": m,
        "n": n,
        "k": k,
        "seed": seed,
        "rotation": len(layers),
        "config": asdict(after),
        "relative_l2": errors,
        "previous_layer": times[0],
        "after_layer": times[1],
        "reverse": reverse,
    }


def catalog_repeats(kernel, args):
    """Use three graph replays and the draft control, matching the main catalog."""
    m, n, k = 64, 7168, 5120
    with gzip.open(HERE / "gfx1201-vllm-initial.json.gz") as archive:
        rows = json.load(archive)["rows"]
    config = next(r["config"] for r in rows if (r["m"], r["n"], r["k"]) == (m, n, k))
    before = NvFp4GemmConfig(**config)
    seed = 494683 + list(PROJECTIONS).index((n, k))
    with (args.folder / f"catalog-{args.index}.jsonl").open("w") as out:
        for trial in range(5):
            weight_seed = seed + trial * 10000
            torch.manual_seed(weight_seed)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            for j in range(2):
                reverse = bool((trial + args.index + j) % 2)
                data = compare(
                    kernel,
                    layers,
                    cols,
                    ref,
                    weight_seed + 100 * m,
                    m,
                    n,
                    k,
                    before,
                    activation=True,
                    refine=True,
                    retile=True,
                    reverse_tuned=reverse,
                )
                data.update(gpu=args.index, trial=trial, reverse=reverse)
                assert data["relative_l2"]["previous"] == data["relative_l2"]["after"]
                print(json.dumps(data), file=out, flush=True)
            del layers, cols, ref


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--index", type=int, choices=(0, 1), required=True)
    parser.add_argument(
        "--catalog",
        action="store_true",
        help="Repeat the three-way M=64 QKV comparison with five seeds",
    )
    args = parser.parse_args()
    if args.catalog:
        with torch.cuda.stream(torch.cuda.Stream()):
            kernel = b.Rdna4FlydslNvFp4LinearKernel(
                b.NvFp4LinearLayerConfig(use_a16=True)
            )
            catalog_repeats(kernel, args)
        return
    path = args.folder / f"balanced-{args.index}.jsonl"
    with torch.cuda.stream(torch.cuda.Stream()), path.open("w") as out:
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        for j, (n, k, sizes) in enumerate(CASES):
            torch.manual_seed(694683 + j)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            for m in sizes:
                for trial in range(2):
                    reverse = bool((trial + args.index) % 2)
                    data = measure(
                        kernel,
                        layers,
                        cols,
                        ref,
                        m,
                        n,
                        k,
                        694683 + 100 * m + trial,
                        reverse,
                    )
                    data.update(gpu=args.index, trial=trial)
                    print(json.dumps(data), file=out, flush=True)
            del layers, cols, ref


if __name__ == "__main__":
    main()
