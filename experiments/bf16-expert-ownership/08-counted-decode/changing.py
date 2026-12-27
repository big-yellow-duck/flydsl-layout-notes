"""Time a stream of changing M=64 inputs with one capture per implementation."""

import argparse
import gzip
import importlib.metadata
import itertools
import json
import os
import random
import statistics
import time
from pathlib import Path

import torch
from compare import ROUTES, E, H, I, K, bench, digest, implementations, tensors
from step_graph import make_call
from worker_probe import routes


@torch.inference_mode()
def measure(rounds, seed):
    # The three graphs will see the exact same storage addresses and contents.
    names = ["07", "solution", "triton"]
    kernels, sources = implementations(names)
    from vllm.model_executor.layers.fused_moe import fused_moe

    orders = list(itertools.permutations(names))
    assert rounds >= 12 and rounds % len(orders) == 0
    records = list(routes())
    random.Random(seed).shuffle(records)
    assert len(records) == 372 and len(records) % len(orders) == 0
    stream = torch.cuda.current_stream()
    x, pair, down = tensors(seed)
    x = x[:64]
    ids = torch.empty((64, K), device="cuda", dtype=torch.int32)
    coeff = torch.empty_like(ids, dtype=torch.float32)
    gpu = (x, pair, down, coeff, ids)
    shape = (64, H, E, I, K)
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    inputs = [
        (
            torch.randn(x.shape, device="cuda", generator=gen).bfloat16(),
            torch.from_numpy(weights).cuda(),
            torch.from_numpy(choices).cuda(),
        )
        for _, choices, weights in records
    ]

    def update(i):
        x.copy_(inputs[i][0])
        coeff.copy_(inputs[i][1])
        ids.copy_(inputs[i][2])

    # Keep all launchers and preallocated buffers alive through the final replay.
    update(0)
    calls = {n: make_call(n, *kernels[n], gpu, shape) for n in names}
    graphs, outputs = {}, {}
    for n, launch in calls.items():
        launch()
        stream.synchronize()
        graphs[n] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[n], stream=stream):
            outputs[n] = launch()
    print("Captured three graphs", flush=True)

    # Check the three replayed results independently against PyTorch. Save
    # their common BF16 result to check every timed replay outside the clock.
    references = []
    errors = dict.fromkeys(names, 0.0)
    for i, (label, _, _) in enumerate(records):
        update(i)
        reference = bench.BENCH["fixed_route_reference"](*gpu)
        for n in names:
            outputs[n].fill_(float("nan"))
            graphs[n].replay()
            errors[n] = max(errors[n], bench.check(outputs[n], reference))
            assert torch.equal(outputs[n], outputs["07"]), (n, label)
        references.append(outputs["07"].clone())
    stream.synchronize()
    print(f"Checked {len(references)} inputs against PyTorch", errors, flush=True)
    # One observation is a complete pass through this fixed, shuffled list.
    # The order rotates at each input. Across six passes each input has seen
    # all six backend permutations. No copy or correctness check is timed.
    samples = {n: [] for n in names}
    exact = 0
    for r in range(rounds):
        times = {n: [] for n in names}
        for i, ref in enumerate(references):
            update(i)
            for out in outputs.values():
                out.fill_(float("nan"))
            stream.synchronize()
            for n in orders[(r + i) % len(orders)]:
                replay = graphs[n].replay
                start = time.perf_counter_ns()
                replay()
                stream.synchronize()
                times[n].append(time.perf_counter_ns() - start)
            for n in names:
                assert torch.equal(outputs[n], ref), (n, r, records[i][0])
                exact += 1
        for n in names:
            samples[n].append(times[n])
        print(r + 1, {k: round(sum(t) / 1e6, 3) for k, t in times.items()}, flush=True)
    totals = {k: [sum(t) / 1000 for t in v] for k, v in samples.items()}
    timing = {
        "samples_us": totals,
        "median_us": {n: statistics.median(v) for n, v in totals.items()},
    }
    return dict(
        sources=sources,
        routes=digest(ROUTES),
        labels=[label for label, _, _ in records],
        arch=torch.cuda.get_device_properties(0).gcnArchName,
        driver_arch_override=os.getenv("HSA_OVERRIDE_GFX_VERSION"),
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        hip=torch.version.hip,
        flydsl=importlib.metadata.version("flydsl"),
        vllm_entrypoint="TritonExperts.apply",
        vllm_config=fused_moe.try_get_optimal_moe_config(
            pair.shape, down.shape, K, None, 64
        ),
        vllm_tuned_or_override=fused_moe.has_configured_moe_config(
            down.shape, None, 64
        ),
        seed=seed,
        rounds=rounds,
        exact_replays=exact,
        max_abs_error=errors,
        orders=orders,
        elapsed_ns=samples,
        comparisons=[bench.compare(timing, b, "solution") for b in ("07", "triton")],
        **timing,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--seed", type=int, default=827)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        report = measure(args.rounds, args.seed)
    args.output.write_bytes(gzip.compress(json.dumps(report).encode(), mtime=0))
    print(report["median_us"], report["comparisons"])
    if not all(r["passed"] for r in report["comparisons"]):
        raise SystemExit("A comparison did not pass")
