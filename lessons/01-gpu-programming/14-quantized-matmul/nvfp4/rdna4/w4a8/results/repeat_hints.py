"""Compare split-K read hints with fresh inputs and reversed graph capture order."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import benchmark as b
import torch
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import select_schedule

CATALOG = [(4096, 14336), (5120, 14336), (5120, 17408)]
EXTRA = [
    (4032, 14336),
    (4096, 12288),
    (4096, 13312),
    (4096, 15360),
    (4096, 17408),
    (4160, 13312),
    (4224, 15360),
    (4352, 16384),
    (4416, 14336),
    (4480, 17408),
    (4608, 12288),
    (4608, 13312),
    (4608, 14336),
    (4608, 17408),
    (4736, 15360),
    (4864, 14336),
    (4992, 16384),
    (5056, 17408),
    (5120, 12288),
    (5120, 13312),
    (5120, 16384),
    (5120, 18432),
    (5120, 32768),
    (5184, 14336),
]


def measure(kernel, layers, cols, ref, m, n, k, seed, reverse):
    from previous.activation import quantize_or_dot
    from previous.config import activation_counter_count, select_activation
    from previous.config import select_schedule as old_schedule
    from previous.wmma import packed_wmma

    activation = select_activation(m, n, k)
    if activation is None:
        before = old_schedule(m, n, k, bf16_conversion=False)
        after = select_schedule(m, n, k, bf16_conversion=False)
        count = 0
    else:
        before = old_schedule(m, n, k)
        after = select_schedule(m, n, k)
        width, columns = activation
        assert not columns
        count = activation_counter_count(before, m, n, k, width)
    assert before.split_k == after.split_k
    torch.manual_seed(seed)
    x = [torch.randn(m, k, device="cuda", dtype=b.BF16) for _ in range(2)]

    def invoke(current, i):
        layer = layers[i]
        a = x[i % 2]
        if current:
            return kernel.apply_weights(layer, a)
        out = a.new_empty((m, n))
        args = (layer.weight, layer.weight_scale, layer.weight_global_scale.reshape(1))
        counters = out.new_empty(count, dtype=torch.int32) if count else None
        if activation is None:
            q, scale = b.ops.scaled_fp8_quant(a, use_per_token_if_dynamic=True)
        else:
            q, scale = quantize_or_dot(a, *args, out, width, 0, counters)
        packed_wmma(q, *args, scale.flatten(), out, before, counters)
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
    assert torch.equal(results[False], results[True]), (m, n, k)
    rng = random.Random(seed)
    timers = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = [[], []]
    order = [False, True]
    for r in range(16):
        rng.shuffle(order)
        for current in order:
            timers[0].record()
            for _ in range(3):
                graphs[current].replay()
            timers[1].record()
            timers[1].synchronize()
            if r >= 3:
                times[current].append(
                    timers[0].elapsed_time(timers[1]) * 1000 / (3 * len(layers))
                )
    return {
        "m": m,
        "n": n,
        "k": k,
        "seed": seed,
        "rotation": len(layers),
        "config": asdict(after),
        "previous": asdict(before),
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
    path = args.folder / f"hints-{args.index}.jsonl"
    with torch.cuda.stream(torch.cuda.Stream()), path.open("w") as out:
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        for j, (n, k) in enumerate(CATALOG + EXTRA):
            sizes = range(32, 66) if (n, k) in CATALOG else (33, 48, 49, 64)
            torch.manual_seed(709291 + j)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            for m in sizes:
                for trial in range(2):
                    reverse = bool((trial + args.index) % 2)
                    seed = 709291 + 100 * m + trial
                    row = measure(kernel, layers, cols, ref, m, n, k, seed, reverse)
                    row.update(gpu=args.index, trial=trial, catalog=(n, k) in CATALOG)
                    print(json.dumps(row), file=out, flush=True)
            del layers, cols, ref


if __name__ == "__main__":
    main()
