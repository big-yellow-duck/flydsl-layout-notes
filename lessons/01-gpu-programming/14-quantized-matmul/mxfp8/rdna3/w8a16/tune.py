"""Tune fused MXFP8 and time complete pipelines from FP8 bytes to BF16 output."""

import argparse
import hashlib
import importlib.util
import inspect
import json
import runpy
import sys
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from math import prod
from pathlib import Path

import torch
from torch._inductor import config as inductor_config

HERE = Path(__file__).resolve().parent
FUSED_PATH = HERE / "03-fused-dequant-matmul/solution.py"
UNFUSED_PATH = HERE / "02-dequant-matmul/solution.py"
# Dynamo resolves function globals through their importable module name.
_spec = importlib.util.spec_from_file_location("mxfp8_fused_solution", FUSED_PATH)
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)
FUSED = vars(_module)
UNFUSED = runpy.run_path(str(UNFUSED_PATH))

_BENCHMARK = runpy.run_path(str(HERE.parents[2] / "benchmark.py"))
capture = _BENCHMARK["capture"]
measure = _BENCHMARK["measure"]
graph_timing_events = _BENCHMARK["graph_timing_events"]
_TUNING = runpy.run_path(str(HERE.parents[2] / "tuning.py"))
VERIFY_SEEDS = (6101, 6202, 6303)
TIMING = "GPU events inside each graph, per complete MXFP8-to-BF16 matmul"
PIPELINES = {
    "fused_mxfp8": "One FlyDSL launch that decodes tiles and runs BF16 WMMA",
    "native_decode_then_matmul": "Two FlyDSL decodes to BF16, followed by torch.matmul",
    "torch_mxfp8_emulation": "TorchInductor decode of both operands to BF16, followed by torch.matmul",
}
_torch_decode_operand = FUSED["torch_dequantize_mxfp8"]


def default_config(shape):
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return FUSED["default_config"](shape, arch=arch)


@torch.compile(fullgraph=True, dynamic=False)
def torch_decode(a, b, a_scales, b_scales):
    decoded_a = _torch_decode_operand(a, a_scales, scale_axis=1)
    decoded_b = _torch_decode_operand(b, b_scales, scale_axis=0)
    return decoded_a, decoded_b


def inputs(shape, seed):
    m, n, _ = shape
    quantized, _, _, expected = FUSED["make_inputs"](shape, seed)
    gpu_inputs = tuple(tensor.cuda() for tensor in quantized)
    storage = torch.full((m * n + 16,), -99, dtype=torch.bfloat16, device="cuda")
    return gpu_inputs, storage, expected.cuda()


def multi_kernel_pipelines(quantized, output):
    # Allocate only storage here. The callbacks must produce both dense operands.
    dense_buffers = tuple(
        torch.empty_like(tensor, dtype=torch.bfloat16) for tensor in quantized[:2]
    )
    return {
        "native_decode_then_matmul": partial(
            UNFUSED["matmul_mxfp8_unfused"],
            *quantized,
            out=output,
            workspace=dense_buffers,
        ),
        "torch_mxfp8_emulation": lambda: torch.matmul(
            *torch_decode(*quantized), out=output
        ),
    }


def verify(
    shape, configs, data, *, seed, graph_gemms, batches, replays, controls=False
):
    m, n, _ = shape
    quantized, storage, expected = data
    output = storage[:-16].view(m, n)

    flip_a, flip_b = (partial(tensor.bitwise_xor_, 128) for tensor in quantized[:2])
    input_checks = [(flip_b, flip_b, -expected)]
    # Fixture exponents stay far from underflow and overflow. Increasing either
    # scale tensor by one doubles every term and the BF16 result exactly.
    for scales in quantized[2:]:
        input_checks.append(
            (partial(scales.add_, 1), partial(scales.sub_, 1), expected * 2)
        )
    callbacks = {
        name: partial(FUSED["matmul_mxfp8"], *quantized, out=output, config=config)
        for name, config in configs.items()
    }
    if controls:
        callbacks.update(multi_kernel_pipelines(quantized, output))

    events = {name: graph_timing_events() for name in callbacks}
    graphs = {
        name: capture(
            callback,
            flip_a,
            output,
            storage[-16:],
            expected,
            graph_gemms,
            events=events[name],
            input_checks=input_checks,
        )
        for name, callback in callbacks.items()
    }
    median_ms, samples, orders = measure(
        graphs, graph_gemms, batches, replays, seed, events=events
    )
    return {
        "seed": seed,
        "replay_modified_inputs": ["A codes", "B codes", "A scales", "B scales"],
        "gemms_per_graph": graph_gemms,
        "graph_replays_per_batch": replays,
        "batches": batches,
        "median_ms": median_ms,
        "effective_tflops": {
            name: 2 * prod(shape) / (ms * 1e9) for name, ms in median_ms.items()
        },
        "samples_ms": samples,
        "batch_orders": orders,
    }


def compare(shape, config=None):
    seed = 13
    if config is None:
        config = default_config(shape)
    return {
        "shape_MNK": shape,
        "config": asdict(config),
        "timing": TIMING,
        "pipelines": PIPELINES,
        **verify(
            shape,
            {"fused_mxfp8": config},
            inputs(shape, seed),
            seed=seed,
            graph_gemms=32,
            batches=7,
            replays=10,
            controls=True,
        ),
    }


def verify_rounds(shape, configs):
    return [
        verify(
            shape,
            configs,
            inputs(shape, seed),
            seed=seed,
            graph_gemms=32,
            batches=7,
            replays=10,
            controls=True,
        )
        for seed in VERIFY_SEEDS
    ]


def make_tuning_case(shape, seed):
    quantized, _, _, expected = FUSED["make_inputs"](shape, seed)
    return _TUNING["cuda_case"](
        quantized, expected, FUSED["matmul_mxfp8"], flip_operand=seed % 2, sign_mask=128
    )


def tune_shape(shape, beam=1):
    warm_start = (
        _TUNING["small_n_configs"](
            FUSED["Config"], shape, "mxfp8", allow_direct_a=False
        )
        if shape in _TUNING["SMALL_N_SHAPES"]
        else ()
    )
    return _TUNING["tune"](
        shape,
        default_config(shape),
        FUSED["validate_config"],
        lambda seed: make_tuning_case(shape, seed),
        allow_direct_a=False,
        beam=beam,
        warm_start=warm_start,
        time_in_graph=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, action="append")
    parser.add_argument(
        "--beam", type=int, default=1, help="Seeds per B route per refinement"
    )
    parser.add_argument(
        "--small-n", action="store_true", help="Include the Stage 16 small-N shapes"
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="Time the installed shape defaults"
    )
    args = parser.parse_args()
    if args.beam < 1:
        parser.error("--beam must be positive")
    torch.set_num_threads(1)
    inductor_config.compile_threads = 1
    shapes = [tuple(shape) for shape in args.shape] if args.shape else FUSED["SHAPES"]
    if args.small_n:
        shapes = list(dict.fromkeys([*shapes, *_TUNING["SMALL_N_SHAPES"]]))
    result = {
        "device": torch.cuda.get_device_name(0),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "timing": TIMING,
        "pipelines": PIPELINES,
        "source_sha256": {
            str(path.relative_to(HERE)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (FUSED_PATH, UNFUSED_PATH)
        },
        "torch_compile_threads": inductor_config.compile_threads,
        "beam": args.beam,
        "native_kernel_sha256": hashlib.sha256(
            inspect.getsource(FUSED["_matmul_mxfp8"]._original_func).encode()
        ).hexdigest(),
        "shapes": [],
    }
    for shape in shapes:
        if min(shape) <= 0:
            parser.error("M, N and K must be positive")
        if args.verify_only:
            print(f"Verifying {shape}", file=sys.stderr, flush=True)
            config = default_config(shape)
            report = {
                "shape_MNK": shape,
                "selected_config": asdict(config),
                "selected_config_name": config.name,
                "selected_lane": "fused_mxfp8",
                "verification": verify_rounds(shape, {"fused_mxfp8": config}),
            }
        else:
            print(f"Tuning {shape}", file=sys.stderr, flush=True)
            report = tune_shape(shape, args.beam)
            finalists = {"fused_mxfp8": FUSED["Config"](**report["selected_config"])}
            report["pipeline_verification"] = verify_rounds(shape, finalists)
        result["shapes"].append(report)
        print(f"{shape} {report['selected_config_name']}", file=sys.stderr, flush=True)
        for row in report["verification"]:
            print(json.dumps(row["median_ms"]), file=sys.stderr, flush=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
