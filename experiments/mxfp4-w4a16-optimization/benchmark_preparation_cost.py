"""Measure preparation, prepared GEMM, and the raw-weight-to-output GPU graph."""

import argparse
import hashlib
import json
import random
import runpy
from functools import partial
from pathlib import Path
from statistics import median

import torch
from benchmark_qwen38_vllm import QUANTIZED, activation, inputs, reference_for
from pruned_paired_build import load_lesson


def capture_preparation(prepare, reference, packed):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = prepare()
    # Validate the captured data movement, including the packed nibbles.
    packed.bitwise_xor_(0x88)
    try:
        graph.replay()
        assert torch.equal(output.packed, reference.packed.bitwise_xor(0x88))
        assert torch.equal(output.scales, reference.scales)
    finally:
        packed.bitwise_xor_(0x88)
    graph.replay()
    assert torch.equal(output.packed, reference.packed)
    return graph


def benchmark(args):
    torch.set_num_threads(4)
    source = json.loads(args.winners.read_bytes())
    row = next(
        r
        for r in source["shapes"]
        if r["projection"] == args.projection and r["shape"][0] == args.m
    )
    m, n, k = row["shape"]
    checkpoint = json.loads((args.weights / "manifest.json").read_bytes())["revision"]
    assert checkpoint == source["checkpoint"]
    assert torch.cuda.get_device_properties(0).gcnArchName == source["arch"]
    packed, scales, dense = inputs(args.weights, args.projection, n, k)
    a = activation(m, k, 3701).cuda()
    expected = reference_for(dense.float())(a)
    storage = torch.full((m * n + 16,), -99, device=a.device, dtype=a.dtype)
    out = storage[:-16].view(m, n)
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    routes = row["routes"]
    paired = min(
        (r for r in routes if r.startswith("05p")),
        key=lambda r: routes[r]["best_known"]["us"],
    )
    graphs = {}
    # Graph replays reference the original device addresses of prepared inputs.
    prepared_inputs = {}
    for lesson_id, route in ((4, "04"), (5, paired)):
        lesson = load_lesson(lesson_id)
        assert (
            hashlib.sha256(Path(lesson["__file__"]).read_bytes()).hexdigest()
            == source["source_sha256"][str(lesson_id)]
        )
        if lesson_id == 4:
            prepare = partial(lesson["prepare_channel_packed_weights"], packed, scales)
            launch = lesson["matmul_mxfp4_channel_packed"]
        else:
            prepare = partial(
                lesson["prepare_paired_k_weights"],
                packed,
                scales,
                pack_channels=int(route[3:]),
            )
            launch = lesson["matmul_mxfp4_paired_k"]
        config = lesson["Config"](**routes[route]["best_known"]["config"])
        compute = partial(launch, a, config=config, out=out)
        prepared_inputs[route] = prepared = prepare()
        prefix = f"0{lesson_id}_"
        graphs[prefix + "prepare"] = capture_preparation(prepare, prepared, packed)
        graphs[prefix + "gemm"] = bench["capture"](
            partial(compute, prepared),
            partial(prepared.packed.bitwise_xor_, 0x88),
            out,
            storage[-16:],
            expected,
            1,
        )
        graphs[prefix + "full"] = bench["capture"](
            lambda compute=compute, prepare=prepare: compute(prepare()),
            partial(packed.bitwise_xor_, 0x88),
            out,
            storage[-16:],
            expected,
            1,
        )
    samples = []
    for seed in range(3701, 3708):
        order = list(graphs)
        random.Random(seed).shuffle(order)
        for name in order:
            graphs[name].replay()
        torch.cuda.synchronize()
        _, times, orders = bench["measure"](graphs, 1, 7, 3, seed)
        samples.append({"seed": seed, "ms": times, "orders": orders})
        print(
            seed, {name: round(median(v), 3) for name, v in times.items()}, flush=True
        )
    # Match steady reuse of already-prepared weights with adjacent GEMM replays.
    gemms = {name: graph for name, graph in graphs.items() if name.endswith("gemm")}
    warm_samples = []
    for seed in range(3701, 3708):
        for _ in range(8):
            for graph in gemms.values():
                graph.replay()
        torch.cuda.synchronize()
        _, times, orders = bench["measure"](gemms, 1, 7, 24, seed)
        warm_samples.append({"seed": seed, "ms": times, "orders": orders})
    for name, graph in graphs.items():
        if name.endswith(("gemm", "full")):
            out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, expected, rtol=0.016, atol=0.03125)
            assert torch.all(storage[-16:] == -99).item()
    report = {
        "projection": args.projection,
        "shape": row["shape"],
        "gpu": torch.cuda.get_device_name(),
        "checkpoint": checkpoint,
        "winners_sha256": hashlib.sha256(args.winners.read_bytes()).hexdigest(),
        "configs": {r: routes[r]["best_known"]["config"] for r in ("04", paired)},
        "method": "GPU event timing of graph replays, inputs resident on GPU. One preparation and/or one GEMM per replay. Seven order seeds, seven shuffled rounds per seed, three replays per round. JIT, graph construction and host transfer excluded.",
        "median_ms": {
            name: median(median(s["ms"][name]) for s in samples) for name in graphs
        },
        "samples": samples,
        "warm_gemm_ms": {
            name: median(median(s["ms"][name]) for s in warm_samples) for name in gemms
        },
        "warm_gemm_samples": warm_samples,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--winners", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--projection", default="mlp_down")
    parser.add_argument("--m", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    benchmark(parser.parse_args())
