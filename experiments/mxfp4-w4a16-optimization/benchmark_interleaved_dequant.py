"""Compare where the fused MXFP4 pipeline decodes its next B stage."""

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

INTERLEAVE = Path(__file__).resolve().parent / "interleave-dequant/solution.py"
TUNING = LESSON.parents[1] / "04-tune-matmul/solution.py"
GRAPH_BENCH = QUANTIZED / "benchmark.py"
PROJECTIONS_TO_TEST = ("mlp_down", "mlp_gate_up")
SCHEDULES = (
    "publish",
    "after_last_step",
    "after_first_step",
    "interleave",
    "fenced_interleave",
)
CALLS, BATCHES, REPLAYS = 2, 7, 4


def schedules(config, word_boundaries):
    steps = config.stage_k // 16
    words = word_boundaries(config)[-1]
    return {
        "publish": (),
        "after_last_step": (0,) * steps + (words,),
        "after_first_step": (0,) + (words,) * steps,
        "interleave": word_boundaries(config),
        "fenced_interleave": word_boundaries(config),
    }


def measure_round(bench, launch, cfg, variants, a, packed, scales, expected, seed):
    storage = torch.full((expected.numel() + 16,), -99, device=a.device, dtype=a.dtype)
    out = storage[:-16].view_as(expected)
    events = {name: bench["graph_timing_events"]() for name in variants}
    graphs = {}
    for name, boundaries in variants.items():
        callback = partial(
            launch,
            a,
            packed,
            scales,
            out=out,
            config=cfg,
            decode_word_boundaries=boundaries,
            fence_decodes=name == "fenced_interleave",
        )
        graphs[name] = bench["capture"](
            callback,
            partial(packed.bitwise_xor_, 0x88),
            out,
            storage[-16:],
            expected,
            CALLS,
            events=events[name],
        )
    for graph in graphs.values():
        graph.replay()
    torch.cuda.synchronize()
    _, samples, order = bench["measure"](
        graphs, CALLS, BATCHES, REPLAYS, seed, events=events
    )
    return {"seed": seed, "samples_ms": samples, "batch_order": order}


def benchmark(args, projection, tuning, fused, word_boundaries, bench):
    n, k = PROJECTIONS[projection]
    packed, scales, dense = inputs(args.weights, projection, n, k)
    expected_for = reference_for(dense.float())
    del dense
    for m in args.m:
        shape = (m, n, k)
        tuned = tuning(shape)
        stages = args.stage_k or ((32, 64) if m == 512 else (tuned.stage_k,))
        for stage_k in stages:
            cfg = replace(tuned, stage_k=stage_k)
            candidates = schedules(cfg, word_boundaries)
            variants = {name: candidates[name] for name in (args.schedule or SCHEDULES)}
            rounds = []
            for seed in args.seeds:
                a = activation(m, k, seed).cuda()
                rounds.append(
                    measure_round(
                        bench,
                        fused.matmul_mxfp4_w4a16,
                        cfg,
                        variants,
                        a,
                        packed,
                        scales,
                        expected_for(a),
                        seed,
                    )
                )
                fused._workspace_for.cache_clear()
            timings = {
                name: median(median(row["samples_ms"][name]) for row in rounds)
                for name in variants
            }
            yield {
                "projection": projection,
                "shape": shape,
                "config": asdict(cfg),
                "lds_bytes": cfg.lds_bytes,
                "decode_word_boundaries": variants,
                "median_ms": timings,
                "rounds": rounds,
            }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--projection", choices=PROJECTIONS_TO_TEST, action="append")
    parser.add_argument("--m", type=int, nargs="+", default=(16, 128, 512))
    parser.add_argument("--stage-k", type=int, choices=(32, 64), nargs="+")
    parser.add_argument("--schedule", choices=SCHEDULES, action="append")
    parser.add_argument("--seeds", type=int, nargs="+", default=(7411, 7412))
    args = parser.parse_args()
    if any(m < 1 or m > 512 for m in args.m):
        parser.error(
            "Use M from 1 through 512, where the prior lesson selects fused matmul"
        )
    torch.set_num_threads(4)
    device = torch.cuda.get_device_properties(0)
    checkpoint = json.loads((args.weights / "manifest.json").read_text())
    tuning = runpy.run_path(str(TUNING))["select_config"]
    lesson = runpy.run_path(str(INTERLEAVE))
    bench = runpy.run_path(str(GRAPH_BENCH))
    root = QUANTIZED.parents[2]
    report = {
        "gpu": device.name,
        "arch": device.gcnArchName,
        "flydsl": version("flydsl"),
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "model": checkpoint["model"],
        "revision": checkpoint["revision"],
        "method": "GPU events inside warmed graphs, with preallocated BF16 output. Shuffled timing "
        "batches, full decoded FP32 reference, sign-flipped and restored graph replays, and output guards.",
        "calls_per_graph": CALLS,
        "batches": BATCHES,
        "replays": REPLAYS,
        "decode_fence_mask": lesson["_fused"].DECODE_FENCE_MASK,
        "source_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__).resolve(),
                INTERLEAVE,
                TUNING,
                LESSON,
                GRAPH_BENCH,
            )
        },
        "cases": [],
    }
    for projection in args.projection or PROJECTIONS_TO_TEST:
        for case in benchmark(
            args,
            projection,
            tuning,
            lesson["_fused"],
            lesson["_decode_word_boundaries"],
            bench,
        ):
            report["cases"].append(case)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(
                projection,
                case["shape"],
                case["config"]["stage_k"],
                case["median_ms"],
                flush=True,
            )


if __name__ == "__main__":
    main()
