"""Replay both selectors on BA and KV-A in both capture orders at and between catalog sizes."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import benchmark as b
import torch
from previous.activation import quantize_or_dot
from previous.config import select_activation as old_activation
from previous.config import select_schedule as old_schedule
from previous.wmma import packed_wmma
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import (
    select_activation,
    select_schedule,
)

SIZES = {
    (96, 5120): (
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        20,
        23,
        24,
        25,
        28,
        31,
        32,
        33,
        36,
        39,
        40,
        41,
        42,
        47,
        48,
        49,
        55,
        56,
        57,
        63,
        64,
        65,
        71,
        72,
        73,
        79,
        80,
        161,
        168,
        176,
        177,
        192,
        193,
        208,
        224,
        225,
        232,
        240,
        241,
        248,
        255,
        256,
    ),
    (576, 7168): (3,),
}


def measure(kernel, layers, cols, ref, m, n, k, seed, reverse):
    before = old_schedule(m, n, k)
    after = select_schedule(m, n, k)
    assert asdict(before) == asdict(after)
    width, columns = old_activation(m, n, k)
    torch.manual_seed(seed)
    x = [torch.randn(m, k, device="cuda", dtype=b.BF16) for _ in range(2)]

    def invoke(current, i):
        layer = layers[i]
        a = x[i % 2]
        if current:
            return kernel.apply_weights(layer, a)
        out = a.new_empty((m, n))
        args = (layer.weight, layer.weight_scale, layer.weight_global_scale.reshape(1))
        prepared = quantize_or_dot(a, *args, out, width, columns)
        if prepared is not None:
            q, scale = prepared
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
    if columns == 48:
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
        "config": select_activation(m, n, k),
        "relative_l2": errors,
        "previous_layer": times[0],
        "after_layer": times[1],
        "reverse": reverse,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--index", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    path = args.folder / f"balanced-{args.index}.jsonl"
    with torch.cuda.stream(torch.cuda.Stream()), path.open("w") as out:
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        torch.manual_seed(694683)
        for (n, k), sizes in SIZES.items():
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
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
