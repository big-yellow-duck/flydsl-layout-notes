"""Replay the paired-K investigation. Use --profile inside a rocprofv3 --selected-regions pass."""

import argparse
import ctypes
import hashlib
import json
import random
import runpy
import tempfile
from functools import partial
from pathlib import Path

import torch
from benchmark_qwen38_vllm import QUANTIZED, activation, inputs, reference_for
from replay_b_staging_experiments import LESSON, load_candidate

REPORT = Path(__file__).with_name("results") / "paired-k-scheduling-gfx1151.json"


def profile_region(enabled):
    library = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    name = "roctxProfilerResume" if enabled else "roctxProfilerPause"
    status = getattr(library, name)(ctypes.c_uint64(0))
    if status:
        raise RuntimeError(f"{name} returned {status}")


def prepare_weights(lesson, packed, scales):
    original = lesson["prepare_channel_packed_weights"](packed, scales)
    n, packed_k = packed.shape
    k = 2 * packed_k
    weights = {"base": original, "remap": original}
    for name, width, k_lanes in (("pairshared", 64, 4), ("pairnative", 128, 8)):
        byte_axes = original.packed.view(
            k // 32, 16 // k_lanes, 2, k_lanes, n // width, width // 8, 4
        )
        paired = byte_axes.permute(0, 4, 1, 3, 5, 2, 6).contiguous()
        assert torch.equal(paired.permute(0, 2, 5, 3, 1, 4, 6), byte_axes)
        weights[name] = lesson["ChannelPackedWeights"](
            paired.view(k, n // 2), original.scales, n
        )
    return weights


def profile(cases, callback, reference):
    rng = random.Random(976)
    activations = {}
    expected = {}
    launches = {}
    outputs = {}
    for label in cases:
        m = int(label.split("/", 1)[0])
        if m not in activations:
            activations[m] = activation(m, 17408, 970).cuda()
            expected[m] = reference(activations[m])
        out = torch.empty_like(expected[m]).contiguous()
        launch, _ = callback(label, activations[m], out)
        for _ in range(4):
            launch()
        torch.testing.assert_close(out, expected[m], atol=0.03125, rtol=0.016)
        outputs[label] = out
        launches[label] = launch

    sequence = []
    for _ in range(7):
        order = list(cases)
        rng.shuffle(order)
        sequence.extend(order)
    torch.cuda.synchronize()
    profile_region(True)
    try:
        for label in sequence:
            launches[label]()
        torch.cuda.synchronize()
    finally:
        profile_region(False)
    for label, out in outputs.items():
        torch.testing.assert_close(
            out, expected[int(label.split("/")[0])], atol=0.03125, rtol=0.016
        )
    return sequence


def benchmark(plan, callback, reference, seeds, batches, replays):
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    result = {}
    for m_text, tags in plan.items():
        m = int(m_text)
        samples = []
        for seed in seeds:
            a = activation(m, 17408, seed).cuda()
            expected = reference(a)
            guard = torch.full(
                (expected.numel() + 16,), -99, device=a.device, dtype=a.dtype
            )
            out = guard[:-16].view_as(expected)
            order = tags.copy()
            random.Random(seed).shuffle(order)
            graphs = {}
            for tag in order:
                launch, flip = callback(f"{m}/{tag}", a, out)
                graphs[tag] = bench["capture"](
                    launch, flip, out, guard[-16:], expected, 4
                )
            for _ in range(3):
                for graph in graphs.values():
                    graph.replay()
            torch.cuda.synchronize()
            _, times, orders = bench["measure"](graphs, 4, batches, replays, seed)
            samples.append(
                {
                    "seed": seed,
                    "us": {k: [t * 1000 for t in v] for k, v in times.items()},
                    "orders": orders,
                }
            )
            del graph, graphs
        result[m_text] = samples
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--profile", choices=["original", "selected", "split512"])
    action.add_argument(
        "--benchmark",
        choices=["issue", "tune", "distance", "verify", "transfer", "verify512"],
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.profile:
        profile_region(False)
    report = json.loads(REPORT.read_text())
    if hashlib.sha256(LESSON.read_bytes()).hexdigest() != report["lesson_sha256"]:
        raise ValueError(
            "The archived variants require the lesson revision recorded in the report."
        )
    torch.set_num_threads(4)
    packed, scales, dense = inputs(args.weights, "mlp_down", 5120, 17408)
    reference = reference_for(dense.float())
    lesson = runpy.run_path(str(LESSON))
    modules = {"base": lesson}
    weights = prepare_weights(lesson, packed, scales)
    with tempfile.TemporaryDirectory() as tmp:

        def callback(label, a, out):
            name = label.split("/", 1)[1].split(":", 1)[0]
            if name not in modules:
                modules[name] = load_candidate(name, Path(tmp), report)
            mod = modules[name]
            prepared = weights[name.split("_")[0]]
            cfg = mod["Config"](**report["configs"][label])
            return (
                partial(
                    mod["matmul_mxfp4_channel_packed"], a, prepared, out=out, config=cfg
                ),
                partial(prepared.packed.bitwise_xor_, 0x88),
            )

        if args.profile:
            result = profile(report["profile_cases"][args.profile], callback, reference)
        else:
            plan = report["bench_plans"][args.benchmark]
            result = benchmark(
                plan["cases"],
                callback,
                reference,
                args.seeds or plan["seeds"],
                plan["batches"],
                plan["replays"],
            )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
