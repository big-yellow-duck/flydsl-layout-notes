"""Time the complete fused and two-launch NVFP4 checkpoint pipelines."""

import argparse
import hashlib
import json
import runpy
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
FORMAT = HERE.parents[1] / "format"
FUSED = HERE / "03-fused-dequant-matmul/solution.py"
UNFUSED = HERE / "02-dequant-matmul/solution.py"
DECODER = FORMAT / "05-scale-reuse/solution.py"
BATCHES, REPLAYS, CALLS_PER_GRAPH = 9, 6, 2


def benchmark_projection(inputs, projection, rows, seed, arch):
    fused = runpy.run_path(str(FUSED))
    unfused = runpy.run_path(str(UNFUSED))
    decoder = runpy.run_path(str(DECODER))
    reference = runpy.run_path(str(FORMAT / "benchmark.py"))["reference"]
    graph_tools = runpy.run_path(str(HERE.parents[2] / "benchmark.py"))
    packed, scales, _ = inputs
    n, packed_k = packed.shape
    k = 2 * packed_k
    if k % 16 or scales.shape != (n, k // 16):
        raise ValueError("The checkpoint must use one scale per 16 weights along K")

    w = torch.empty((n, k), dtype=torch.bfloat16, device=packed.device)
    reference_w = reference(decoder, *inputs, k, True)
    unfused["dequantize_scale_group"](*inputs, k, out=w, scale_is_divisor=True)
    assert torch.equal(w.view(torch.int16), reference_w.view(torch.int16))
    for m in rows:
        rng = torch.Generator(device=packed.device).manual_seed(seed + m)
        a = torch.randn(
            (m, k), dtype=torch.bfloat16, device=packed.device, generator=rng
        )
        expected = torch.mm(a, reference_w.T)
        storage = torch.full(
            (m * n + 16,), -99, dtype=torch.bfloat16, device=packed.device
        )
        c = storage[:-16].view(m, n)
        guard = storage[-16:]

        launch_fused = partial(
            fused["matmul_nvfp4_w4a16"], a, *inputs, out=c, scale_is_divisor=True
        )
        launch_unfused = partial(
            unfused["matmul_nvfp4_unfused"],
            a,
            *inputs,
            out=c,
            workspace=w,
            scale_is_divisor=True,
        )

        def flip_weights():
            packed.bitwise_xor_(0x88)

        graphs = {}
        for name, launch in (("fused", launch_fused), ("unfused", launch_unfused)):
            graphs[name] = graph_tools["capture"](
                launch, flip_weights, c, guard, expected, CALLS_PER_GRAPH
            )
        for graph in graphs.values():
            graph.replay()
        torch.cuda.synchronize()
        medians, samples, order = graph_tools["measure"](
            graphs, CALLS_PER_GRAPH, BATCHES, REPLAYS, seed
        )
        yield {
            "projection": projection,
            "M_N_K": [m, n, k],
            "fused_config": asdict(fused["default_config"]((m, n, k), arch=arch)),
            "unfused_decoder_config": asdict(
                unfused["GFX1151_CONFIGS"].get((n, k), unfused["Config"]())
                if arch == "gfx1151"
                else unfused["Config"]()
            ),
            "median_ms": medians,
            "samples_ms": samples,
            "batch_order": order,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--projection", action="append", required=True)
    parser.add_argument("--m", type=int, action="append")
    parser.add_argument("--seed", type=int, default=12021)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = args.m or (1, 16, 128)
    if min(rows) < 1:
        parser.error("M must be positive")
    if torch.version.hip is None or not torch.cuda.is_available():
        parser.error("This benchmark requires a ROCm GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    load_checkpoint = runpy.run_path(str(FORMAT / "benchmark.py"))["checkpoint_inputs"]
    report = {
        "device": torch.cuda.get_device_name(),
        "arch": arch,
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "seed": args.seed,
        "batches": BATCHES,
        "replays": REPLAYS,
        "calls_per_graph": CALLS_PER_GRAPH,
        "source_sha256": {
            key: hashlib.sha256(path.read_bytes()).hexdigest()
            for key, path in (
                ("benchmark", Path(__file__)),
                ("fused", FUSED),
                ("unfused", UNFUSED),
                ("decoder", DECODER),
            )
        },
        "cases": [],
    }
    with torch.no_grad():
        for projection in args.projection:
            inputs = load_checkpoint(args.checkpoint, projection)
            for case in benchmark_projection(inputs, projection, rows, args.seed, arch):
                report["cases"].append(case)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(projection, case["M_N_K"], case["median_ms"], flush=True)
            del inputs


if __name__ == "__main__":
    main()
