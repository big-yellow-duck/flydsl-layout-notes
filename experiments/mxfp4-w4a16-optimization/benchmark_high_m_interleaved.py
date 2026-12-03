"""Compare fixed and independently tuned MXFP4 decode schedules at M=512–4096."""

import argparse
import hashlib
import json
import multiprocessing
import os
import runpy
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
from benchmark_interleaved_dequant import GRAPH_BENCH, INTERLEAVE
from benchmark_large_tiles import DECODER
from benchmark_qwen38_vllm import LESSON, PROJECTIONS, activation, inputs, reference_for
from tune_interleaved_dequant import (
    Candidate,
    cache_release,
    interleaved,
    leaders,
    legal,
    measure,
    paired_ratios,
    prepare_worker,
    screen,
)

HERE = Path(__file__).resolve().parent
PRIOR = HERE / "results/interleaved-retune-gfx1151.json"
ROWS = (512, 1024, 2048, 4096)
PROJECTIONS_TO_TEST = ("mlp_down", "mlp_gate_up")
SELECTION_SEEDS = (8121, 8122)
VERIFICATION_SEEDS = (8131, 8132, 8133, 8134)
BATCHES, REPLAYS = 5, 2


def initial_options(fixed, previous, word_boundaries, fused, shape):
    yield Candidate(fixed)
    yield interleaved(fixed, word_boundaries)
    yield from previous.values()

    # Candidates cover smaller wave tiles for register pressure, and taller
    # tiles that let more rows reuse a B decode inside one workgroup.
    geometries = [
        (128, 128, 32, 2, 4),
        (256, 64, 32, 4, 2),
        (256, 128, 32, 4, 2),
        (256, 64, 64, 4, 2),
        (256, 128, 64, 2, 4),
        (512, 64, 32, 4, 2),
        (512, 64, 32, 8, 1),
    ]
    if shape[0] >= 1024:
        geometries.append((384, 64, 32, 4, 2))
    for tile_m, tile_n, stage_k, waves_m, waves_n in geometries:
        cfg = replace(
            fixed,
            group_tile_m=tile_m,
            group_tile_n=tile_n,
            stage_k=stage_k,
            waves_per_group_m=waves_m,
            waves_per_group_n=waves_n,
        )
        if legal(fused, cfg, shape):
            yield Candidate(cfg)
            yield interleaved(cfg, word_boundaries)
            if stage_k == 64:
                yield interleaved(cfg, word_boundaries, midpoint=True)


def refinements(candidate):
    cfg = candidate.config
    for change in (
        {"traversal_group_m": 4 if cfg.traversal_group_m == 1 else 1},
        {"k_unroll": 2 if cfg.k_unroll == 1 else 1},
        {"right_cache_modifier": 2 if cfg.right_cache_modifier == 0 else 0},
    ):
        yield Candidate(replace(cfg, **change), candidate.bounds)


def benchmark_case(
    fused,
    bench,
    pool,
    word_boundaries,
    decode,
    packed,
    scales,
    expected_for,
    workspace,
    shape,
    prior,
):
    m, _, k = shape
    fixed = fused.Config(**prior["verification_options"]["publish_incumbent"]["config"])
    previous = {
        name: Candidate(fused.Config(**entry["config"]), tuple(entry["bounds"]))
        for name, entry in prior["selected"].items()
    }
    candidates = initial_options(fixed, previous, word_boundaries, fused, shape)
    a = activation(m, k, 8111).cuda()
    expected = expected_for(a)
    first, first_log = screen(
        bench, fused, pool, candidates, packed, scales, a, expected, 8111, shape
    )
    second_options = list(
        dict.fromkeys(
            variant
            for mode in ("publish", "fenced")
            for candidate in leaders(first, mode, 1)
            for variant in refinements(candidate)
            if variant not in first
        )
    )
    second, second_log = screen(
        bench, fused, pool, second_options, packed, scales, a, expected, 8112, shape
    )
    candidates = list(
        dict.fromkeys(
            c
            for mode in ("publish", "fenced")
            for scores in (first, second)
            for c in leaders(scores, mode, 2)
        )
    )
    finalists = {str(i): c for i, c in enumerate(candidates)}
    finalists["fixed_publish"] = Candidate(fixed)
    finalists["fixed_fenced"] = interleaved(fixed, word_boundaries)
    del a, expected

    def launch(
        a, packed, scales, *, config, out, decode_word_boundaries, fence_decodes
    ):
        if config is None:
            decode(packed, scales, k, out=workspace)
            return torch.mm(a, workspace.T, out=out)
        return fused.matmul_mxfp4_w4a16(
            a,
            packed,
            scales,
            config=config,
            out=out,
            decode_word_boundaries=decode_word_boundaries,
            fence_decodes=fence_decodes,
        )

    def replay(options, seeds, batches):
        rounds = []
        for seed in seeds:
            a = activation(m, k, seed).cuda()
            rounds.append(
                measure(
                    bench,
                    launch,
                    options,
                    packed,
                    scales,
                    a,
                    expected_for(a),
                    seed,
                    batches=batches,
                    replays=REPLAYS,
                )
            )
            cache_release(vars(fused), "matmul_mxfp4_w4a16")
        return rounds

    selection = replay(finalists, SELECTION_SEEDS, 3)
    scores = {
        name: median(paired_ratios(selection, name, "fixed_publish"))
        for name in finalists
    }
    selected = {
        mode: finalists[
            min(
                (name for name, c in finalists.items() if c.mode == mode),
                key=scores.get,
            )
        ]
        for mode in ("publish", "fenced")
    }
    verification_options = selected | {
        "fixed_publish": finalists["fixed_publish"],
        "fixed_fenced": finalists["fixed_fenced"],
        "publish_on_fenced": Candidate(selected["fenced"].config),
        "two_launch": Candidate(None),
    }
    verification = replay(verification_options, VERIFICATION_SEEDS, BATCHES)
    return {
        "shape": shape,
        "selected": {name: c.record() for name, c in selected.items()},
        "verification_options": {
            name: c.record() if c.config is not None else None
            for name, c in verification_options.items()
        },
        "median_ms": {
            name: median(median(r["ms"][name]) for r in verification)
            for name in verification_options
        },
        "paired_change_pct": {
            name: [
                100 * (ratio - 1)
                for ratio in paired_ratios(verification, treatment, control)
            ]
            for name, treatment, control in (
                ("tuned", "fenced", "publish"),
                ("fixed", "fixed_fenced", "fixed_publish"),
                ("on_fenced_geometry", "fenced", "publish_on_fenced"),
            )
        },
        "verification": verification,
        "selection_options": {name: c.record() for name, c in finalists.items()},
        "selection": selection,
        "geometry_trials": first_log,
        "refinement_trials": second_log,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--work", type=Path, required=True, help="FlyDSL compilation cache"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--projection", choices=PROJECTIONS_TO_TEST, action="append")
    parser.add_argument("--m", type=int, choices=ROWS, nargs="+", default=ROWS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.cuda.get_device_properties(0)
    os.environ.update(
        FLYDSL_GPU_ARCH=device.gcnArchName.split(":")[0],
        FLYDSL_RUNTIME_CACHE_DIR=str(args.work.resolve()),
        FLYDSL_RUNTIME_ENABLE_CACHE="1",
    )
    # Match the cache signature used by the offline compiler.
    fused = SimpleNamespace(**runpy.run_path(str(LESSON)))
    word_boundaries = runpy.run_path(str(INTERLEAVE))["_decode_word_boundaries"]
    decode = runpy.run_path(str(DECODER))["dequantize_mxfp4"]
    bench = runpy.run_path(str(GRAPH_BENCH))
    prior = {
        r["projection"]: r
        for r in json.loads(PRIOR.read_text())["cases"]
        if r["shape"][0] == 512
    }
    checkpoint = json.loads((args.weights / "manifest.json").read_text())
    root = HERE.parents[1]
    sources = (
        Path(__file__).resolve(),
        LESSON,
        INTERLEAVE,
        DECODER,
        GRAPH_BENCH,
        HERE / "tune_interleaved_dequant.py",
        HERE / "pruned_paired_build.py",
        PRIOR,
    )
    report = {
        "gpu": device.name,
        "arch": device.gcnArchName,
        "flydsl": version("flydsl"),
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "model": checkpoint["model"],
        "revision": checkpoint["revision"],
        "method": "GPU events inside warmed graphs. Screen both schedules, refine their leaders, select on two fresh seeds, and verify on four held-out seeds in shuffled batches. Every timed graph is checked against an FP32 reference and replayed with sign-flipped and restored packed weights.",
        "batches": BATCHES,
        "replays": REPLAYS,
        "calls_per_graph": 2,
        "source_sha256": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
        "cases": [],
    }
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=prepare_worker,
    ) as pool:
        for projection in args.projection or PROJECTIONS_TO_TEST:
            n, k = PROJECTIONS[projection]
            packed, scales, dense = inputs(args.weights, projection, n, k)
            expected_for = reference_for(dense.float())
            del dense
            workspace_storage = torch.empty(
                n * k + 16, device=packed.device, dtype=torch.bfloat16
            )
            workspace_storage[-16:] = -99
            workspace = workspace_storage[:-16].view(n, k)
            for m in args.m:
                case = benchmark_case(
                    fused,
                    bench,
                    pool,
                    word_boundaries,
                    decode,
                    packed,
                    scales,
                    expected_for,
                    workspace,
                    (m, n, k),
                    prior[projection],
                )
                assert (workspace_storage[-16:] == -99).all().item(), (
                    "Dense workspace guard changed"
                )
                report["cases"].append({"projection": projection} | case)
                temporary = args.output.with_suffix(".tmp")
                temporary.write_text(json.dumps(report, indent=2) + "\n")
                temporary.replace(args.output)
                print(
                    projection,
                    (m, n, k),
                    case["median_ms"],
                    case["paired_change_pct"]["tuned"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
