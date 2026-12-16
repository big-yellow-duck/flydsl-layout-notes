"""Replay the short-batch selectors on both R9700s, reversing capture order."""

import argparse
import json
import random
from pathlib import Path

import benchmark as b
import short_shapes
import torch
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import (
    select_activation as current_activation,
)
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import (
    small_wmma_rows,
)


def measure(kernel, layers, cols, ref, m, n, k, seed, reverse):
    from previous import config as previous_config
    from previous.activation import quantize_or_dot
    from previous.config import activation_counter_count, select_activation
    from previous.config import select_schedule as old_schedule
    from previous.wmma import packed_wmma

    before = old_schedule(m, n, k)
    rows = small_wmma_rows(m, n, k)
    after = (*current_activation(m, n, k), rows)
    width, columns = select_activation(m, n, k)

    old_rows = (
        previous_config.small_wmma_rows(m, n, k)
        if hasattr(previous_config, "small_wmma_rows")
        else 0
    )
    previous = (width, columns, old_rows)
    count = 0 if columns else activation_counter_count(before, m, n, k, width)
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
        prepared = quantize_or_dot(a, *args, out, width, columns, counters)
        if prepared is None:
            return out
        q, scale = prepared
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
    exact = torch.equal(results[False], results[True])
    if after == previous:
        assert exact, (m, n, k)
    baseline = results[False].float()
    delta = ((results[True].float() - baseline).norm() / baseline.norm()).item()
    assert delta < 0.005, (m, n, k, delta)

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
        "config": after,
        "previous": previous,
        "relative_l2": errors,
        "exact": exact,
        "delta": delta,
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
    parser.add_argument("--packed-max", action="store_true")
    args = parser.parse_args()
    if args.packed_max:
        import packed_shapes as shapes

        base_seed = 479921
    else:
        shapes = short_shapes
        base_seed = 141521
    path = args.folder / f"short-{args.index}.jsonl"
    with torch.cuda.stream(torch.cuda.Stream()), path.open("w") as out:
        kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
        for j, (n, k) in enumerate(shapes.SHAPES):
            torch.manual_seed(base_seed + j)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            for m in shapes.batches(n, k):
                for trial in range(2):
                    gpu = args.index
                    reverse = bool((trial + gpu + j + m) % 2)
                    seed = base_seed + 100 * m + trial
                    row = measure(kernel, layers, cols, ref, m, n, k, seed, reverse)
                    row.update(gpu=gpu, trial=trial, catalog=(n, k) in shapes.MODELS)
                    print(json.dumps(row), file=out, flush=True)
            del layers, cols, ref


if __name__ == "__main__":
    main()
