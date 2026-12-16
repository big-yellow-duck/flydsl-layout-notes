"""Compare two BF16 selectors on both R9700s with reversed graph capture order."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import benchmark as b
import torch
from cache_shapes import cases
from previous import activation as control
from previous import config as old
from previous import wmma as prior_wmma
from vllm.model_executor.kernels.linear.nvfp4 import rdna4_flydsl as prod
from vllm.model_executor.kernels.linear.nvfp4.rdna4 import activation, config, wmma


def measure(
    kernel, layers, cols, ref, seed, m, n, k, reverse, *, input_count=2, warmup=3
):
    a = config.select_activation(m, n, k)
    assert a == old.select_activation(m, n, k)
    prepared = a is not None
    current = config.select_schedule(m, n, k, bf16_conversion=prepared)
    prior = old.select_schedule(m, n, k, bf16_conversion=prepared)
    before, after = asdict(prior), asdict(current)
    if after.get("group_tile_m") == 80 or (
        after.get("group_tile_m") == 64
        and before["waves_per_group_m"] != after["waves_per_group_m"]
    ):
        assert prior.split_k == current.split_k
    else:
        assert all(
            before[key] == after[key]
            for key in before
            if key not in ("left_cache_modifier", "right_cache_modifier")
        )
    torch.manual_seed(seed)
    inputs = [
        torch.randn(m, k, device="cuda", dtype=b.BF16) for _ in range(input_count)
    ]
    graphs = {}
    results = {}
    # Install each schedule only for graph capture. Both paths run vLLM's
    # complete custom op, with the same inputs and packed layer buffers.
    project = wmma.packed_wmma
    quantize = activation.quantize_or_dot
    overlap = activation.overlap_prefill
    try:
        for use_new in (reverse, not reverse):
            wmma.packed_wmma = project if use_new else prior_wmma.packed_wmma
            prod.select_schedule = (
                config.select_schedule if use_new else old.select_schedule
            )
            activation.quantize_or_dot = (
                quantize if use_new else control.quantize_or_dot
            )
            prod.overlap_rows = config.overlap_rows if use_new else old.overlap_rows
            activation.overlap_prefill = overlap if use_new else control.overlap_prefill
            for i in range(2):
                kernel.apply_weights(layers[i], inputs[i])
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                for i, layer in enumerate(layers):
                    y = kernel.apply_weights(layer, inputs[i % input_count])
            g.replay()
            graphs[use_new] = g
            results[use_new] = y
    finally:
        wmma.packed_wmma = project
        prod.select_schedule = config.select_schedule
        activation.quantize_or_dot = quantize
        activation.overlap_prefill = overlap
        prod.overlap_rows = config.overlap_rows
    y = results[True]
    assert torch.equal(y, results[False]) and torch.isfinite(y).all(), (m, n, k)
    q, scale = b.ops.scaled_fp8_quant(
        inputs[(len(layers) - 1) % input_count], use_per_token_if_dynamic=True
    )
    rows = b.indices(m)
    expected = (q.view(torch.uint8)[rows].view(b.FP8).float() @ ref.T) * scale.reshape(
        m, 1
    )[rows]
    err = (
        (y[rows[:, None], cols].float() - expected).norm()
        / expected.norm().clamp_min(1e-20)
    ).item()
    assert err < 0.005, (m, n, k, err)
    rng = random.Random(seed)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    order = [False, True]
    times = [[], []]
    replays = 3 if m <= 128 else 1
    for r in range(warmup + 13):
        rng.shuffle(order)
        for flag in order:
            # Stabilize the cache policy before timing each variant.
            graphs[flag].replay()
            events[0].record()
            for _ in range(replays):
                graphs[flag].replay()
            events[1].record()
            events[1].synchronize()
            if r >= warmup:
                times[flag].append(
                    events[0].elapsed_time(events[1]) * 1000 / (replays * len(layers))
                )
    return {
        "m": m,
        "n": n,
        "k": k,
        "seed": seed,
        "rotation": len(layers),
        "reverse": reverse,
        "activation": a,
        "schedule": after,
        "previous": before,
        "relative_l2": err,
        "exact": True,
        "previous_layer": times[0],
        "after_layer": times[1],
    }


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
            torch.manual_seed(496519 + j)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            for m in ms:
                reverse = bool((gpu + j + m) % 2)
                r = measure(
                    kernel, layers, cols, ref, 761389 + j * 10000 + m, m, n, k, reverse
                )
                print(json.dumps(dict(r, gpu=gpu)), file=file, flush=True)
            del layers, cols, ref
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
