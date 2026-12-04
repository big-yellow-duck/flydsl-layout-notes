"""Time complete projection paths from BF16 activations and MXFP4 checkpoint rows."""

import argparse
import json
import runpy
from functools import partial
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
fused = runpy.run_path(str(ROOT / "03-fused-dequant-matmul/solution.py"))
dense = runpy.run_path(str(ROOT / "02-dequant-matmul/solution.py"))
bf16 = runpy.run_path(
    str(ROOT.parents[1] / "rdna3/w4a16/02-dequant-matmul/solution.py")
)
bench = runpy.run_path(str(ROOT.parents[2] / "benchmark.py"))
Config = fused["Config"]
PROJECTIONS = {"down": (5120, 17408), "gate_up": (34816, 5120)}


def staging_paths(a, packed, scales):
    staged = runpy.run_path(str(ROOT / "05-lds-bank-conflicts/solution.py"))
    repack = runpy.run_path(str(ROOT / "06-repacked-weights/solution.py"))
    rows = 16 if a.shape[0] <= 16 else 64
    settings = {"group_tile_m": rows, "right_cache_modifier": 0, "k_unroll": 2}

    def checkpoint(mode):
        config = staged["Config"](**settings, b_lds_layout=mode)
        return staged["matmul_mxfp4_padded_lds"](
            a.to(torch.float8_e4m3fn), packed, scales, config=config
        )

    prepared = repack["repack_mxfp4_weights"](packed, scales)

    def word_major():
        config = repack["Config"](**settings, b_lds_layout="padding")
        return repack["matmul_mxfp4_repacked"](
            a.to(torch.float8_e4m3fn), prepared, config=config
        )

    paths = {
        mode: partial(checkpoint, mode)
        for mode in ("baseline", "padding", "padding_swizzle")
    }
    paths["prepared_forward"] = word_major
    return paths


def measure_shape(m, n, k, staging):
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    packed = torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8)
    scales = torch.randint(117, 126, (n, k // 32), device="cuda", dtype=torch.uint8)

    def dense_bf16():
        return torch.nn.functional.linear(
            a, bf16["dequantize_mxfp4"](packed, scales, k)
        )

    def dense_fp8():
        return dense["dense_fp8_linear"](
            a.to(torch.float8_e4m3fn), dense["dequantize_mxfp4"](packed, scales, k)
        )

    def fused_projection(rows, dtype):
        config = Config(group_tile_m=rows, right_cache_modifier=0, k_unroll=2)
        return fused["_checkpoint_matmul"](
            a.to(dtype), packed, scales, dtype=dtype, config=config
        )

    paths = {
        "dense_bf16": dense_bf16,
        "dense_fp8": dense_fp8,
        "tile16": lambda: fused_projection(16, torch.float8_e4m3fn),
        "tile64": lambda: fused_projection(64, torch.float8_e4m3fn),
        "tile16_bf16": lambda: fused_projection(16, torch.bfloat16),
        "tile64_bf16": lambda: fused_projection(64, torch.bfloat16),
    }
    if staging:
        paths = staging_paths(a, packed, scales)
    # Check 16 channels spread over the projection against an independent decoder.
    columns = torch.linspace(0, n - 1, 16, device=a.device).long()
    w = bf16["_reference_weights"](packed[columns], scales[columns], k).float()
    reference = a.float() @ w.T
    fp8_a = a.to(torch.float8_e4m3fn).float()
    fused_reference = fp8_a @ w.T
    rounded = fp8_a @ w.to(torch.float8_e4m3fn).float().T
    graphs = {}
    for label, run in paths.items():
        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run()
        graph.replay()
        values = output[:, columns].float()
        expected = reference if label.endswith("bf16") else fused_reference
        if label == "dense_fp8":
            expected = rounded
        torch.testing.assert_close(
            values, expected.bfloat16().float(), rtol=0.016, atol=0.125
        )
        graphs[label] = graph
    medians, samples, _ = bench["measure"](graphs, 1, 5, 5, 1337)
    return {
        "shape": [m, n, k],
        "median_ms": medians,
        "samples_ms": samples,
        "relative_fp8_rmse": ((rounded - reference).norm() / reference.norm()).item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, nargs="+", default=[1, 16, 64, 256, 512, 1024])
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--staging",
        action="store_true",
        help="Compare three LDS layouts and a prepared word-major forward",
    )
    args = parser.parse_args()
    torch.manual_seed(13)
    results = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cases": [],
    }
    for n, k in PROJECTIONS.values():
        for m in args.m:
            case = measure_shape(m, n, k, args.staging)
            results["cases"].append(case)
            print(case["shape"], case["median_ms"], flush=True)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
