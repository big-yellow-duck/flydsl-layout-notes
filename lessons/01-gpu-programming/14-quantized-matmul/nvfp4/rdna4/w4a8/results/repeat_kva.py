"""Replay both KV-A selectors in both capture orders at and between catalog sizes."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import benchmark as b
import torch
from previous.activation import quantize_or_dot
from previous.config import select_activation
from previous.config import select_schedule as old_schedule
from previous.wmma import packed_wmma
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import select_schedule

N, K = 576, 7168
SIZES = (
    129,
    157,
    177,
    192,
    203,
    224,
    225,
    256,
    257,
    279,
    289,
    304,
    320,
    321,
    358,
    384,
    401,
    417,
    433,
    448,
    449,
    486,
    512,
    513,
    551,
    576,
    577,
    608,
    609,
    639,
    681,
    732,
    769,
    823,
    876,
    921,
    960,
    961,
    999,
    1024,
    1025,
    1071,
    1088,
    1281,
    1321,
    1367,
    1413,
    1471,
    1499,
    1536,
)


def measure(kernel, layers, cols, ref, m, seed, reverse):
    before = old_schedule(m, N, K)
    after = select_schedule(m, N, K)
    assert asdict(before) != asdict(after)
    width, columns = select_activation(m, N, K)
    assert not columns
    torch.manual_seed(seed)
    x = [torch.randn(m, K, device="cuda", dtype=b.BF16) for _ in range(2)]

    def invoke(current, i):
        layer = layers[i]
        a = x[i % 2]
        if current:
            return kernel.apply_weights(layer, a)
        out = a.new_empty((m, N))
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
    if before.workgroup_split_k == after.workgroup_split_k == 2:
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
        "n": N,
        "k": K,
        "seed": seed,
        "rotation": len(layers),
        "config": asdict(after),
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
        layers, cols, ref = b.prepare(kernel, args.weights, N, K)
        for m in SIZES:
            for trial in range(2):
                reverse = bool((trial + args.index) % 2)
                data = measure(
                    kernel, layers, cols, ref, m, 694683 + 100 * m + trial, reverse
                )
                data.update(gpu=args.index, trial=trial)
                print(json.dumps(data), file=out, flush=True)


if __name__ == "__main__":
    main()
