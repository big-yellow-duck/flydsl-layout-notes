"""Compare RDNA 3 B staging and direct B fragments on matched schedules."""

import argparse
import json
import runpy
import statistics
import sys
from dataclasses import asdict, replace
from functools import partial

import torch
from benchmark_lds_buffers import LESSONS, measure, paired_ratios
from benchmark_qwen38_vllm import QUANTIZED

LESSON_PATHS = {
    "03": ("03-fused-dequant-matmul", "matmul_mxfp4_w4a16"),
    "04": ("04-tune-matmul", "matmul_mxfp4_tuned"),
    "05": ("05-lds-bank-conflicts", "matmul_mxfp4_padded_lds"),
    "06": ("06-repacked-weights", "matmul_mxfp4_repacked"),
    "07": ("07-double-buffered-lds", "matmul_mxfp4_repacked"),
}
SHAPES = ((4, 128, 256), (16, 256, 1024), (128, 5120, 8192))
SEEDS = (6101, 6102, 6103)


def inputs(shape):
    _, n, k = shape
    rng = torch.Generator(device="cuda").manual_seed(513)
    packed = torch.randint(
        256, (n, k // 2), generator=rng, device="cuda", dtype=torch.uint8
    )
    scales = torch.randint(
        121, 128, (n, k // 32), generator=rng, device="cuda", dtype=torch.uint8
    )
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    dense = torch.empty((n, k), dtype=torch.float32, device="cuda")
    shift = scales.to(torch.int32) - 127
    for start in range(0, n, 256):
        rows = slice(start, start + 256)
        words = packed[rows]
        codes = torch.stack((words & 15, words >> 4), dim=-1).reshape(-1, k // 32, 32)
        magnitudes = levels[(codes & 7).long()]
        signed = torch.where(codes & 8 != 0, -magnitudes, magnitudes)
        dense[rows] = torch.ldexp(signed, shift[rows, :, None]).view(-1, k)
    return packed, scales, dense


def measure_shape(bench, modules, shape):
    m, _, k = shape
    packed, scales, dense = inputs(shape)
    for label, (module, launch) in modules.items():
        if "repack_mxfp4_weights" in module:
            prepared = module["repack_mxfp4_weights"](packed, scales)
            arguments, words, scale_bytes = (prepared,), prepared.words, prepared.scales
        else:
            arguments, words, scale_bytes = (packed, scales), packed, scales
        geometry = {
            "group_tile_m": 16 if m <= 16 else 128,
            "group_tile_n": 32 if m <= 16 else 128,
            "stage_k": 32,
            "waves_per_group_m": 1 if m <= 16 else 2,
            "waves_per_group_n": 1 if m <= 16 else 2,
            "k_unroll": 1,
            "split_k": 1,
            "left_in_registers": m <= 16,
        }
        config = module["Config"](**geometry)
        register = replace(config, right_in_registers=True)
        rounds = []
        for seed in SEEDS:
            rng = torch.Generator(device="cuda").manual_seed(seed)
            a = (
                torch.randn((m, k), device="cuda", generator=rng) * (k**-0.5)
            ).bfloat16()
            expected = torch.nn.functional.linear(a.float(), dense).bfloat16()
            routes = {
                name: (
                    partial(launch, a, *arguments, config=current),
                    words,
                    scale_bytes,
                )
                for name, current in (("lds", config), ("registers", register))
            }
            torch.testing.assert_close(
                routes["lds"][0]().view(torch.int16),
                routes["registers"][0]().view(torch.int16),
            )
            rounds.append(measure(bench, routes, expected, seed, batches=7, replays=3))
        medians = {
            name: statistics.median(row["median_ms"][name] for row in rounds)
            for name in routes
        }
        ratios = paired_ratios(rounds, "registers", "lds")
        print(label, shape, medians, ratios, file=sys.stderr, flush=True)
        yield {
            "lesson": label,
            "shape": shape,
            "config": asdict(config),
            "lds_bytes": {"lds": config.lds_bytes, "registers": register.lds_bytes},
            "median_ms": medians,
            "paired_register_over_lds": ratios,
            "rounds": rounds,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lessons", choices=LESSON_PATHS, nargs="+", default=tuple(LESSON_PATHS)
    )
    parser.add_argument(
        "--shape", nargs=3, action="append", type=int, metavar=("M", "N", "K")
    )
    args = parser.parse_args()
    modules = {}
    for label in args.lessons:
        directory, name = LESSON_PATHS[label]
        module = runpy.run_path(str(LESSONS / directory / "solution.py"))
        modules[label] = module, module[name]
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    gpu = torch.cuda.get_device_properties(0)
    print(
        json.dumps(
            {
                "device": gpu.name,
                "arch": gpu.gcnArchName,
                "cases": [
                    case
                    for shape in args.shape or SHAPES
                    for case in measure_shape(bench, modules, shape)
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
