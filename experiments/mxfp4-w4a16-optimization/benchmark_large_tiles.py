"""Compare larger fused MXFP4 schedules on the Quark MLP projections."""

import argparse
import hashlib
import json
import runpy
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch
from benchmark_qwen38_vllm import (
    LESSON,
    PROJECTIONS,
    QUANTIZED,
    activation,
    inputs,
    reference_for,
)

HERE = Path(__file__).resolve().parent
DECODER = LESSON.parents[1] / "02-dequant-matmul/solution.py"
GRAPH_BENCH = QUANTIZED / "benchmark.py"
PRIOR = HERE / "results/tuned-checkpoint-03-vs-05-gfx1151.json"
ROWS = (1, 16, 32, 64, 128, 256, 512, 513, 768, 1024, 2048)
PROJECTIONS_TO_TEST = ("mlp_down", "mlp_gate_up")
CALLS, BATCHES, REPLAYS = 2, 7, 3


def configs(fused, shape, prior):
    config = fused["Config"]
    default = fused["default_config"](shape)
    options = {"default": default}
    if shape in prior:
        options["prior_tuned"] = config(**prior[shape])

    m, _, _ = shape
    nv16 = config(
        group_tile_n=128, stage_k=64, waves_per_group_n=4, split_k=2, k_unroll=2
    )
    if m <= 16:
        options["nv16_k64"] = nv16
    elif m <= 64:
        m32 = replace(
            nv16, group_tile_m=32, group_tile_n=64, k_unroll=1, right_cache_modifier=0
        )
        m64 = config(
            group_tile_m=64,
            stage_k=32,
            waves_per_group_m=2,
            waves_per_group_n=1,
            split_k=2,
            k_unroll=2,
        )
        m64_k64 = replace(
            m64,
            stage_k=64,
            waves_per_group_m=1,
            waves_per_group_n=2,
            right_cache_modifier=0,
        )
        options.update(
            {
                name: cfg
                for name, cfg in {
                    "nv16_k64": nv16,
                    "m32_k64": m32,
                    "m64_k32": m64,
                    "m64_k64": m64_k64,
                }.items()
                if cfg not in options.values()
            }
        )
    else:
        nv128 = config(
            group_tile_m=128,
            group_tile_n=128,
            stage_k=64,
            waves_per_group_n=4,
            split_k=1,
            k_unroll=1,
            left_in_registers=False,
        )
        options["nv128_k32"] = replace(nv128, stage_k=32)
        options["nv128_k64"] = nv128
        # The prior M512 winner used the same geometry and cache modifier zero.
        mx128 = replace(nv128, stage_k=32, right_cache_modifier=0)
        if mx128 not in options.values():
            options["mx128_k32"] = mx128
        if m == 128:
            options["k64_only"] = replace(default, stage_k=64)
            options["four_waves_only"] = replace(default, waves_per_group_n=4)
            options["m64_only"] = replace(default, group_tile_m=64)
        if m >= 256:
            nv256 = replace(nv128, group_tile_m=256, waves_per_group_m=2)
            options["nv256_k32"] = replace(nv256, stage_k=32)
            options["nv256_k64"] = nv256
    for value in options.values():
        fused["validate_config"](value, shape)
    return options


def measure_round(fused, decode, bench, options, packed, scales, w, a, expected, seed):
    storage = torch.full((expected.numel() + 16,), -99, device=a.device, dtype=a.dtype)
    out = storage[:-16].view_as(expected)

    def unfused():
        decode(packed, scales, a.shape[1], out=w)
        torch.mm(a, w.T, out=out)

    launches = {
        name: partial(
            fused["matmul_mxfp4_w4a16"], a, packed, scales, out=out, config=cfg
        )
        for name, cfg in options.items()
    }
    launches["default"] = partial(launches["default"], config=None)
    launches["unfused"] = unfused
    events = {name: bench["graph_timing_events"]() for name in launches}
    graphs = {
        name: bench["capture"](
            launch,
            partial(packed.bitwise_xor_, 0x88),
            out,
            storage[-16:],
            expected,
            CALLS,
            events=events[name],
        )
        for name, launch in launches.items()
    }
    for graph in graphs.values():
        graph.replay()
    torch.cuda.synchronize()
    _, samples, orders = bench["measure"](
        graphs, CALLS, BATCHES, REPLAYS, seed, events=events
    )
    return {"seed": seed, "samples_ms": samples, "batch_order": orders}


def benchmark(weights, projection, rows, seeds, fused, decode, bench, prior):
    n, k = PROJECTIONS[projection]
    packed, scales, dense = inputs(weights, projection, n, k)
    expected_for = reference_for(dense.float())
    del dense
    storage = torch.empty(n * k + 16, device=packed.device, dtype=torch.bfloat16)
    storage[-16:] = -99
    w = storage[:-16].view(n, k)
    for m in rows:
        shape = (m, n, k)
        options = configs(fused, shape, prior)
        rounds = []
        for seed in seeds:
            a = activation(m, k, seed).cuda()
            rounds.append(
                measure_round(
                    fused,
                    decode,
                    bench,
                    options,
                    packed,
                    scales,
                    w,
                    a,
                    expected_for(a),
                    seed,
                )
            )
            fused["_workspace_for"].cache_clear()
        assert (storage[-16:] == -99).all().item(), (
            "Dense weight workspace guard changed"
        )
        timings = {
            name: median(median(row["samples_ms"][name]) for row in rounds)
            for name in (*options, "unfused")
        }
        yield {
            "projection": projection,
            "shape": shape,
            "configs": {name: asdict(cfg) for name, cfg in options.items()},
            "lds_bytes": {name: cfg.lds_bytes for name, cfg in options.items()},
            "median_ms": timings,
            "rounds": rounds,
        }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--projection", choices=PROJECTIONS_TO_TEST, action="append")
    parser.add_argument("--m", type=int, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=(4601, 4602))
    args = parser.parse_args()
    rows = args.m or ROWS
    if min(rows) <= 0:
        parser.error("M must be positive")
    torch.set_num_threads(4)
    device = torch.cuda.get_device_properties(0)
    checkpoint = json.loads((args.weights / "manifest.json").read_text())
    fused = runpy.run_path(str(LESSON))
    decode = runpy.run_path(str(DECODER))["dequantize_mxfp4"]
    bench = runpy.run_path(str(GRAPH_BENCH))
    prior = {
        tuple(row["shape"]): row["routes"]["lesson03"]["config"]
        for row in json.loads(PRIOR.read_text())["rows"]
    }
    report = {
        "gpu": device.name,
        "arch": device.gcnArchName,
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "model": checkpoint["model"],
        "revision": checkpoint["revision"],
        "method": "GPU events inside warmed graphs. Shuffled batches per activation seed. "
        "Preallocated output and dense decode workspace. Full decoded FP32 reference, sign-flipped "
        "and restored graph replays, output and dense workspace guards.",
        "calls_per_graph": CALLS,
        "batches": BATCHES,
        "replays": REPLAYS,
        "source_sha256": {
            str(path.relative_to(HERE.parents[1])): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in (Path(__file__).resolve(), LESSON, DECODER, GRAPH_BENCH, PRIOR)
        },
        "cases": [],
    }
    for projection in args.projection or PROJECTIONS_TO_TEST:
        for case in benchmark(
            args.weights, projection, rows, args.seeds, fused, decode, bench, prior
        ):
            report["cases"].append(case)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(projection, case["shape"], case["median_ms"], flush=True)


if __name__ == "__main__":
    main()
