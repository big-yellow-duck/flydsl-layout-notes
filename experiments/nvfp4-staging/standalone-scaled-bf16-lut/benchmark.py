"""Measure native, prepared, and prepare-plus-decode standalone NVFP4 graphs."""

import argparse
import hashlib
import json
import runpy
import statistics
import sys
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
QUANT = HERE.parents[2] / "lessons/01-gpu-programming/14-quantized-matmul"
FORMAT = QUANT / "nvfp4/rdna3/format"
format_benchmark = runpy.run_path(str(FORMAT / "benchmark.py"))
CANDIDATE = HERE / "solution.py"
PROJECTIONS = ("down", "gate")
THREADS = (32, 64, 128, 256)


def capture(launch, events, launches):
    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        events[0].record()
        for _ in range(launches):
            launch()
        events[1].record()
    return graph


def compare_case(baseline, candidate, timer, label, inputs, divisor, seed):
    packed = inputs[0]
    n, packed_k = packed.shape
    k = 2 * packed_k
    expected = format_benchmark["reference"](baseline, *inputs, k, divisor)
    flipped = (-expected).view(torch.int16)
    storage = torch.full((n * k + 16,), -99, device=packed.device, dtype=torch.bfloat16)
    out, guard = storage[:-16].view(n, k), storage[-16:]
    launches = 8 if n * k < 2**20 else 1
    pack = partial(candidate["repack_nvfp4_weights"], *inputs, scale_is_divisor=divisor)
    prepared = pack()
    decode = partial(candidate["dequantize_scaled_bf16_lut"], out=out)
    native = partial(
        baseline["dequantize_scale_group"],
        *inputs,
        k,
        out=out,
        scale_is_divisor=divisor,
    )
    native_configs = format_benchmark["configurations"](baseline["Config"])
    default = baseline["GFX1151_CONFIGS"].get((n, k), baseline["Config"]())
    routes = {"native_default": (native, packed)}
    for name, config in native_configs.items():
        routes[f"native_{name}"] = (partial(native, config=config), packed)
    for threads in THREADS:
        config = candidate["Config"](threads)
        routes[f"prepared_t{threads}"] = (
            partial(decode, prepared, config=config),
            prepared.words,
        )

        def cold(config=config):
            return decode(pack(), config=config)

        routes[f"checkpoint_t{threads}"] = (cold, packed)

    events, graphs = {}, {}
    for name, (launch, flip) in routes.items():
        events[name] = timer["graph_timing_events"]()
        graphs[name] = capture(launch, events[name], launches)
        flip.bitwise_xor_(0x88)
        try:
            out.fill_(float("nan"))
            graphs[name].replay()
            if not torch.equal(out.view(torch.int16), flipped):
                raise AssertionError(
                    f"{label}: {name} failed sign-flipped graph replay"
                )
        finally:
            flip.bitwise_xor_(0x88)
        graphs[name].replay()
        if not torch.equal(out.view(torch.int16), expected.view(torch.int16)):
            raise AssertionError(f"{label}: {name} changed the output bits")
        if not torch.all(guard == -99).item():
            raise AssertionError(f"{label}: {name} wrote outside the output")
    medians, samples, orders = timer["measure"](
        graphs, launches, 9, 5, seed, events=events
    )
    winners = {
        path: min((name for name in routes if name.startswith(path)), key=medians.get)
        for path in ("native_", "prepared_", "checkpoint_")
    }
    paired = {}
    for path in ("prepared_", "checkpoint_"):
        selected = samples[winners[path]]
        control = samples[winners["native_"]]
        paired[path] = 100 * (
            statistics.median(a / b for a, b in zip(selected, control, strict=True)) - 1
        )
    return {
        "source": label,
        "shape": [n, k],
        "divisor": divisor,
        "graph_launches": launches,
        "tensor_sha256": [
            hashlib.sha256(tensor.cpu().contiguous().numpy()).hexdigest()
            for tensor in inputs
        ],
        "native_gfx1151_default": asdict(default),
        "native_configs": {
            name: asdict(config) for name, config in native_configs.items()
        },
        "winner": winners,
        "median_us": {name: ms * 1000 for name, ms in medians.items()},
        "samples_us": {
            name: [ms * 1000 for ms in values] for name, values in samples.items()
        },
        "paired_pct": paired,
        "order": orders,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape", nargs=2, type=int, action="append", metavar=("N", "K")
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Qwen safetensors file or six-tensor subset"
    )
    parser.add_argument("--projection", choices=PROJECTIONS, action="append")
    parser.add_argument("--seeds", nargs="+", type=int, default=(141701, 141703))
    args = parser.parse_args()
    if args.projection and not args.checkpoint:
        parser.error("--projection requires --checkpoint")
    shapes = args.shape or format_benchmark["SHAPES"]
    group_k = format_benchmark["GROUP_K"]
    for n, k in shapes:
        if n < 1 or k < group_k or k % group_k:
            parser.error("N must be positive and K must contain complete K16 groups")
    paths = {"baseline": format_benchmark["TUNED"], "candidate": CANDIDATE}
    modules = [runpy.run_path(str(path)) for path in paths.values()]
    timer = runpy.run_path(str(QUANT / "benchmark.py"))
    gpu = torch.cuda.get_device_properties()
    report = {
        "gpu": gpu.name,
        "arch": gpu.gcnArchName,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "flydsl": version("flydsl"),
        "source_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in paths.items()
        },
        "runs": [],
    }

    def inputs(seed):
        for n, k in shapes:
            yield "synthetic", format_benchmark["synthetic"](n, k, seed), False
        if args.checkpoint:
            for name in args.projection or PROJECTIONS:
                prefix = f"model.language_model.layers.0.mlp.{name}_proj"
                yield (
                    name,
                    format_benchmark["checkpoint_inputs"](args.checkpoint, prefix),
                    True,
                )

    with torch.inference_mode():
        for seed in args.seeds:
            cases = []
            for label, tensors, divisor in inputs(seed):
                result = compare_case(*modules, timer, label, tensors, divisor, seed)
                cases.append(result)
                times = result["median_us"]
                winners = {
                    key: (route, times[route])
                    for key, route in result["winner"].items()
                }
                print(
                    seed,
                    label,
                    result["shape"],
                    winners,
                    result["paired_pct"],
                    file=sys.stderr,
                    flush=True,
                )
            report["runs"].append({"seed": seed, "cases": cases})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
