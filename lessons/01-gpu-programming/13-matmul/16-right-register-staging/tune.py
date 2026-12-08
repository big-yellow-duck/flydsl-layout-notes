"""Tune both B staging routes and compare BF16 with torch.matmul."""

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

import solution
import torch

HERE = Path(__file__).resolve().parent
QUANTIZED = HERE.parents[1] / "14-quantized-matmul"
KERNELS = {
    "bf16": HERE / "solution.py",
    "mxfp4-scalar": QUANTIZED / "mxfp4/rdna3/w4a16/benchmark_flat_decode.py",
    "mxfp4-arithmetic": QUANTIZED / "mxfp4/rdna3/w4a16/benchmark_fused_arithmetic.py",
    "mxfp4-lut": QUANTIZED / "mxfp4/rdna3/w4a16/03-fused-dequant-matmul/solution.py",
    "mxfp8": QUANTIZED / "mxfp8/rdna3/w8a16/03-fused-dequant-matmul/solution.py",
    "nvfp4-scalar": QUANTIZED / "nvfp4/rdna3/w4a16/results/baselines/scalar-dequant/solution.py",
    "nvfp4-arithmetic": QUANTIZED / "nvfp4/rdna3/w4a16/results/baselines/fused-arithmetic/solution.py",
    "nvfp4-lut": QUANTIZED / "nvfp4/rdna3/w4a16/results/baselines/fused-lut/solution.py",
    "nvfp4-reuse": QUANTIZED / "nvfp4/rdna3/w4a16/03-fused-dequant-matmul/solution.py",
}
SHAPES = ((16, 1, 4096), (16, 7, 4128), (128, 16, 4096))
GRAPH_GEMMS = 16
VERIFY_SEEDS = (4101, 4202, 4303)
ROUTES = ("lds", "registers")
TORCH_BASELINE = "torch.matmul"


def make_case(name, modules, shape):
    m, n, k = shape
    generator = torch.Generator().manual_seed(4404)
    if name == "mxfp8":
        inputs, dense_a, dense_b, _ = modules[name]["make_inputs"](shape, 4404)
        flip_mask = 0x80
    elif name.startswith("nvfp4"):
        source = modules["nvfp4-arithmetic"]
        inputs = source["_random_inputs"](shape, 4404)
        dense_a, packed, scales, tensor_scale = inputs
        dense_b = source["_reference_b"](packed, scales, tensor_scale, k)
        if name == "nvfp4-reuse":
            # Repack the same logical weights in checkpoint (N, K) order.
            codes = torch.stack((packed & 15, packed >> 4), dim=-1)
            codes = codes.reshape(k, n).T.contiguous()
            packed = codes[:, ::2] | (codes[:, 1::2] << 4)
            inputs = (dense_a, packed, scales.T.contiguous(), tensor_scale)
        flip_mask = 0x88
    else:
        dense_a = torch.randn((m, k), generator=generator).bfloat16()
        dense_b = torch.randn((k, n), generator=generator).bfloat16()
        if name == "bf16":
            inputs = (dense_a, dense_b)
            flip_mask = None
        else:
            encoder = modules["mxfp4-lut" if name == "mxfp4-lut" else "mxfp4-arithmetic"]
            packed, scales, dense_b = encoder["quantize_mxfp4"](dense_b)
            inputs = (dense_a, packed, scales)
            flip_mask = 0x88
    expected = (dense_a.float() @ dense_b.float()).bfloat16().cuda()
    tensors = tuple(tensor.cuda() for tensor in inputs)
    flip = tensors[1].neg_ if flip_mask is None else partial(tensors[1].bitwise_xor_, flip_mask)
    return tensors, expected, flip


def launch_for(name, modules, tensors, shape, output):
    module = modules[name]
    if name == "bf16":
        return partial(module["matmul_bf16"], *tensors, out=output), module
    if name == "mxfp8":
        return partial(module["matmul_mxfp8"], *tensors, out=output), module

    format_name = name.split("-")[0]
    if not name.endswith("-scalar"):
        kernel = module[f"matmul_{format_name}_w4a16"]
        return partial(kernel, *tensors, out=output), module

    a, *compressed_b = tensors
    _, n, k = shape
    b = torch.empty((k, n), device=a.device, dtype=torch.bfloat16)
    dequantize = module[f"dequantize_{format_name}"]
    dense = modules["bf16"]

    def launch(config):
        dequantize(*compressed_b, k, out=b)
        return dense["matmul_bf16"](a, b, out=output, config=config)

    return launch, dense


def candidates(shape, *, left_in_registers):
    _, n, k = shape
    tile_n = 16 if n <= 16 else 32
    split = 4 if k >= 1024 else 1
    secondary_split = 2 if split == 4 else 4
    # The first is the matched pair. Each row tests the same settings for both routes.
    geometry = (
        (16, tile_n, 32, split, 2),
        (16, tile_n, 16, split, 2),
        (16, tile_n, 64, split, 1),
        (16, tile_n, 32, secondary_split, 2),
        (32, tile_n, 32, split, 2),
    )
    for tile_m, tile_n, stage_k, split_k, unroll in geometry:
        yield {
            "group_tile_m": tile_m,
            "group_tile_n": tile_n,
            "waves_per_group_n": 1,
            "stage_k": stage_k,
            "split_k": split_k,
            "k_unroll": unroll,
            "left_in_registers": left_in_registers,
        }


def bf16_candidates(shape):
    base = list(candidates(shape, left_in_registers=True))
    yield from base
    matched = base[0]
    m, _, k = shape
    splits = (1, 2, 4) if k >= 256 else (1,)
    for stage_k in (16, 32, 64):
        for split_k in splits:
            for k_unroll in (1, 2, 4):
                geometry = {
                    **matched,
                    "stage_k": stage_k,
                    "split_k": split_k,
                    "k_unroll": k_unroll,
                }
                if geometry not in base:
                    yield geometry
            yield {
                **matched,
                "stage_k": stage_k,
                "split_k": split_k,
                "left_in_registers": False,
            }
    if m >= 32:
        # Compare a larger per-wave tile, cooperating M waves, and independent M groups.
        for packing in (
            {"group_tile_m": 32},
            {"group_tile_m": 32, "waves_per_group_m": 2},
            {"wave_groups_m": 2},
        ):
            for stage_k in (32, 64):
                for split_k in (1, 4):
                    geometry = {**matched, **packing, "stage_k": stage_k, "split_k": split_k}
                    if geometry not in base:
                        yield geometry


def compare(name, modules, shared, shape, lds_buffer_stages=1):
    m, n, _ = shape
    inputs, expected, flip = make_case(name, modules, shape)
    storage = torch.full((m * n + 16,), -99, device="cuda", dtype=torch.bfloat16)
    c = storage[:-16].view(m, n)
    launch, config_module = launch_for(name, modules, inputs, shape, c)
    graphs, configs = {}, {}
    events = {} if name == "mxfp8" else None
    geometries = (
        bf16_candidates(shape)
        if name == "bf16"
        else candidates(shape, left_in_registers=name != "mxfp8")
    )
    for index, geometry in enumerate(geometries):
        if name == "bf16":
            geometry = {**geometry, "lds_buffer_stages": lds_buffer_stages}
        for route in ROUTES:
            config = config_module["Config"](**geometry, right_in_registers=route == "registers")
            config_module["validate_config"](config, shape)
            label = f"{route}-{index}"
            if events is not None:
                events[label] = shared["graph_timing_events"]()
            graphs[label] = shared["capture"](
                partial(launch, config=config), flip, c, storage[-16:], expected, GRAPH_GEMMS,
                events=events[label] if events is not None else None,
            )
            configs[label] = {**asdict(config), "lds_bytes": config.lds_bytes}

    baseline = {}
    if name == "bf16":
        baseline[TORCH_BASELINE] = shared["capture"](
            partial(torch.matmul, *inputs, out=c),
            flip, c, storage[-16:], expected, GRAPH_GEMMS,
        )
    prelim, screen_samples, screen_orders = shared["measure"](
        graphs, GRAPH_GEMMS, 5, 5, 4404, events=events
    )
    matched = {route: f"{route}-0" for route in ROUTES}
    shortlist_size = 3 if baseline else 1
    shortlisted = {
        route: sorted(
            (label for label in graphs if label.startswith(f"{route}-")), key=prelim.get
        )[:shortlist_size]
        for route in ROUTES
    }
    verification_graphs = {label: graphs[label] for label in matched.values()}
    for labels in shortlisted.values():
        verification_graphs.update((label, graphs[label]) for label in labels)
    verification_graphs.update(baseline)
    rounds = []
    for seed in VERIFY_SEEDS:
        medians, samples, orders = shared["measure"](
            verification_graphs, GRAPH_GEMMS, 7, 8, seed, events=events
        )
        rounds.append({"seed": seed, "median_ms": medians, "samples_ms": samples, "batch_orders": orders})
    verified = {
        label: statistics.median(row["median_ms"][label] for row in rounds)
        for label in verification_graphs
    }
    finalists = {
        route: min((label for label in verified if label.startswith(f"{route}-")), key=verified.get)
        for route in ROUTES
    }
    result = {
        "kernel": name,
        "shape_MNK": shape,
        "timing_events": "inside each graph" if events is not None else "around each batch of replays",
        "configs": configs,
        "screen_median_ms": prelim,
        "matched": matched,
        "finalists": finalists,
        "verified_median_ms": verified,
        "verification_rounds": rounds,
    }
    if baseline:
        if any(
            sample <= 0
            for samples in (screen_samples, *(row["samples_ms"] for row in rounds))
            for durations in samples.values()
            for sample in durations
        ):
            raise RuntimeError("GPU event timing returned a nonpositive duration")
        winner = min(finalists.values(), key=verified.get)
        result.update(
            torch_baseline=TORCH_BASELINE,
            input_strides=[list(tensor.stride()) for tensor in inputs],
            screen_samples_ms=screen_samples,
            screen_batch_orders=screen_orders,
            shortlisted=shortlisted,
            flydsl_winner=winner,
            fastest=min((*finalists.values(), TORCH_BASELINE), key=verified.get),
            speedup_vs_torch={
                route: verified[TORCH_BASELINE] / verified[label]
                for route, label in finalists.items()
            },
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", nargs=3, type=int, action="append")
    parser.add_argument("--kernel", action="append", choices=KERNELS)
    parser.add_argument(
        "--lds-buffer-stages", type=int, choices=(1, 2), default=1,
        help="Set LDS depth for the BF16 comparison",
    )
    args = parser.parse_args()
    shapes = tuple(map(tuple, args.shape)) if args.shape else SHAPES
    if any(min(shape) <= 0 for shape in shapes):
        parser.error("M, N, and K must be positive")

    kernels = args.kernel or KERNELS
    if "nvfp4-reuse" in kernels and any(k % 16 for _, _, k in shapes):
        parser.error("The nvfp4-reuse kernel requires K divisible by 16")
    torch.set_num_threads(1)
    dependencies = set(kernels) | {"bf16", "mxfp4-arithmetic", "nvfp4-arithmetic"}
    modules = {
        name: runpy.run_path(str(path)) for name, path in KERNELS.items()
        if name in dependencies and name != "bf16"
    }
    modules["bf16"] = vars(solution)
    shared = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    report = {
        "device": torch.cuda.get_device_name(0),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "graph_gemms": GRAPH_GEMMS,
        "timing": "GPU events / graph replay with shared warm inputs and preallocated output",
        "input_seed": 4404,
        "source_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in {
                **{name: KERNELS[name] for name in modules},
                "tune": Path(__file__),
                "graph_harness": QUANTIZED / "benchmark.py",
            }.items()
        },
        "cases": [],
    }
    for shape in shapes:
        for name in kernels:
            result = compare(name, modules, shared, shape, args.lds_buffer_stages)
            report["cases"].append(result)
            us = {label: round(ms * 1000, 3) for label, ms in result["verified_median_ms"].items()}
            print(name, shape, us, result["finalists"], file=sys.stderr, flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
