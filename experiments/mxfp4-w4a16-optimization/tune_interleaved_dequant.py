"""Tune publication-time decode and fenced interleaving on both Quark projections."""

import argparse
import hashlib
import json
import multiprocessing
import os
import random
import runpy
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from typing import Any

import torch
from benchmark_interleaved_dequant import GRAPH_BENCH, INTERLEAVE, TUNING
from benchmark_qwen38_vllm import LESSON, PROJECTIONS, activation, inputs, reference_for
from pruned_paired_build import prebuild
from tune_pruned_lessons import cache_release, prepare_worker

PROJECTIONS_TO_TEST = ("mlp_down", "mlp_gate_up")
TILES = {
    # M rows: (M tile, N tile, M waves, N waves)
    16: (
        (16, 32, 1, 1),
        (16, 64, 1, 2),
        (16, 64, 1, 4),
        (16, 128, 1, 4),
        (16, 128, 1, 8),
    ),
    32: (
        (16, 64, 1, 4),
        (32, 32, 2, 1),
        (32, 64, 1, 2),
        (32, 64, 1, 4),
        (32, 64, 2, 2),
        (32, 128, 1, 4),
        (32, 128, 2, 4),
    ),
    64: (
        (32, 64, 1, 4),
        (64, 32, 2, 1),
        (64, 64, 1, 2),
        (64, 64, 2, 1),
        (64, 64, 2, 2),
        (64, 128, 2, 2),
        (64, 128, 2, 4),
        (64, 128, 4, 2),
    ),
    128: (
        (64, 64, 2, 2),
        (64, 128, 2, 4),
        (128, 64, 1, 4),
        (128, 64, 2, 2),
        (128, 64, 4, 2),
        (128, 128, 1, 4),
        (128, 128, 2, 2),
        (128, 128, 2, 4),
        (128, 128, 4, 2),
    ),
    256: (
        (128, 64, 2, 2),
        (128, 64, 4, 2),
        (128, 128, 1, 4),
        (128, 128, 2, 4),
        (256, 64, 2, 2),
        (256, 64, 4, 2),
        (256, 128, 2, 4),
        (256, 128, 4, 2),
    ),
}
TILES[512] = TILES[256]
MODES = ("publish", "fenced")
SELECTION_SEEDS = (7621, 7622)
VERIFICATION_SEEDS = (7631, 7632, 7633, 7634)
CALLS = 2


@dataclass(frozen=True)
class Candidate:
    config: Any
    bounds: tuple[int, ...] = ()

    @property
    def mode(self):
        return "fenced" if self.bounds else "publish"

    def record(self):
        return {"config": asdict(self.config), "bounds": self.bounds}


def interleaved(config, word_boundaries, *, midpoint=False):
    bounds = word_boundaries(config)
    # The midpoint option splits a K64 stage with one pair of scheduling fences.
    # A one-word stage needs its only word before the final WMMA step.
    if midpoint or bounds[-2] == 0:
        steps, words = len(bounds) - 1, bounds[-1]
        bounds = (
            (0,) * (steps // 2) + ((words + 1) // 2,) * (steps - steps // 2) + (words,)
        )
    return Candidate(config, bounds)


def geometries(incumbent, shape):
    m, _, _ = shape
    yield incumbent
    for stage_k in (32, 64):
        yield replace(incumbent, stage_k=stage_k)
        for bm, bn, wm, wn in TILES[m]:
            yield replace(
                incumbent,
                group_tile_m=bm,
                group_tile_n=bn,
                stage_k=stage_k,
                waves_per_group_m=wm,
                waves_per_group_n=wn,
                wave_groups_m=1,
                wave_groups_n=1,
                left_in_registers=m <= 64,
                split_k=2 if m <= 64 else 1,
                k_unroll=2 if m <= 64 else 1,
            )
    if m <= 128:
        for split_k in (1, 2, 4):
            yield replace(incumbent, split_k=split_k)


def refinements(candidate, shape, word_boundaries):
    cfg = candidate.config
    m, _, _ = shape
    edits = (
        {"right_cache_modifier": 2 if cfg.right_cache_modifier == 0 else 0},
        {"left_cache_modifier": 2 if cfg.left_cache_modifier == 0 else 0},
        {"left_in_registers": not cfg.left_in_registers},
        {"split_k": 2 if cfg.split_k == 1 else 1},
        {"k_unroll": 2 if cfg.k_unroll == 1 else 1},
        {"k_unroll": 4} if m <= 64 else {"traversal_group_m": 4},
    )
    for change in edits:
        variant = replace(cfg, **change)
        yield (
            interleaved(variant, word_boundaries)
            if candidate.bounds
            else Candidate(variant)
        )
    if candidate.bounds and cfg.stage_k == 64:
        yield interleaved(cfg, word_boundaries, midpoint=True)


def legal(fused, cfg, shape):
    try:
        fused.validate_config(cfg, shape)
    except ValueError:
        return False
    return True


def build(job):
    shape, cfg, bounds = job
    result = prebuild(
        3, shape, 64, cfg, checkpoint_kernel=LESSON, fenced_decode_boundaries=bounds
    )
    return None if result["ok"] else result["error"]


def measure(
    bench, launch, options, packed, scales, a, expected, seed, *, batches, replays
):
    storage = torch.full((expected.numel() + 16,), -99, dtype=a.dtype, device=a.device)
    out = storage[:-16].view_as(expected)
    order = list(options)
    random.Random(seed).shuffle(order)
    graphs, events, captured = {}, {}, {}
    for name in order:
        candidate = options[name]
        if candidate not in captured:
            captured[candidate] = name
            events[name] = bench["graph_timing_events"]()
            callback = partial(
                launch,
                a,
                packed,
                scales,
                out=out,
                config=candidate.config,
                decode_word_boundaries=candidate.bounds,
                fence_decodes=bool(candidate.bounds),
            )
            try:
                graphs[name] = bench["capture"](
                    callback,
                    partial(packed.bitwise_xor_, 0x88),
                    out,
                    storage[-16:],
                    expected,
                    CALLS,
                    events=events[name],
                )
            except AssertionError as error:
                raise AssertionError(
                    f"Incorrect output for {name} {candidate}"
                ) from error
    for graph in graphs.values():
        graph.replay()
    torch.cuda.synchronize()
    _, times, orders = bench["measure"](
        graphs, CALLS, batches, replays, seed, events=events
    )
    return {
        "seed": seed,
        "ms": {name: times[captured[c]] for name, c in options.items()},
        "batch_order": orders,
    }


def screen(bench, fused, pool, candidates, packed, scales, a, expected, seed, shape):
    options = {str(i): c for i, c in enumerate(dict.fromkeys(candidates))}
    print("screen", shape, len(options), flush=True)
    jobs = [(shape, asdict(c.config), c.bounds) for c in options.values()]
    failures = dict(zip(options, pool.map(build, jobs), strict=True))
    ready = {name: c for name, c in options.items() if failures[name] is None}
    record = measure(
        bench,
        fused.matmul_mxfp4_w4a16,
        ready,
        packed,
        scales,
        a,
        expected,
        seed,
        batches=3,
        replays=2,
    )
    cache_release(vars(fused), "matmul_mxfp4_w4a16")
    scores = {c: median(record["ms"][name]) for name, c in ready.items()}
    log = [
        c.record()
        | (
            {"compile_error": failures[name]}
            if failures[name]
            else {"samples_ms": record["ms"][name]}
        )
        for name, c in options.items()
    ]
    return scores, log


def leaders(scores, mode, limit):
    return sorted((c for c in scores if c.mode == mode), key=scores.get)[:limit]


def paired_ratios(rounds, treatments, control):
    return [
        median(
            x / y
            for x, y in zip(row["ms"][treatments], row["ms"][control], strict=True)
        )
        for row in rounds
    ]


def tune_one(
    fused, word_boundaries, bench, pool, incumbent, packed, scales, expected_for, shape
):
    m, _, k = shape
    screen_a = activation(m, k, 7611).cuda()
    expected = expected_for(screen_a)
    initial = []
    for cfg in geometries(incumbent, shape):
        if legal(fused, cfg, shape):
            initial.extend((Candidate(cfg), interleaved(cfg, word_boundaries)))
    args = (bench, fused, pool)
    inputs_to_screen = (packed, scales, screen_a, expected)
    first, first_log = screen(*args, initial, *inputs_to_screen, 7611, shape)
    if any(not leaders(first, mode, 1) for mode in MODES):
        raise RuntimeError(f"One schedule had no runnable geometry at {shape}")

    second_candidates = [
        variant
        for mode in MODES
        for c in leaders(first, mode, 2)
        for variant in refinements(c, shape, word_boundaries)
        if variant not in first and legal(fused, variant.config, shape)
    ]
    second, second_log = screen(
        *args, second_candidates, *inputs_to_screen, 7612, shape
    )
    finalists = list(
        dict.fromkeys(
            c
            for mode in MODES
            for scores in (first, second)
            for c in leaders(scores, mode, 3)
        )
    )
    options = {str(i): c for i, c in enumerate(finalists)}
    options["publish_incumbent"] = Candidate(incumbent)

    def rounds(options, seeds, *, batches, replays):
        results = []
        for seed in seeds:
            a = activation(m, k, seed).cuda()
            results.append(
                measure(
                    bench,
                    fused.matmul_mxfp4_w4a16,
                    options,
                    packed,
                    scales,
                    a,
                    expected_for(a),
                    seed,
                    batches=batches,
                    replays=replays,
                )
            )
            cache_release(vars(fused), "matmul_mxfp4_w4a16")
        return results

    selection = rounds(options, SELECTION_SEEDS, batches=5, replays=2)
    scores = {
        name: median(paired_ratios(selection, name, "publish_incumbent"))
        for name in options
    }
    selected = {
        mode: options[
            min((name for name, c in options.items() if c.mode == mode), key=scores.get)
        ]
        for mode in MODES
    }
    verification_options = selected | {
        "publish_on_fenced": Candidate(selected["fenced"].config),
        "fenced_on_publish": interleaved(selected["publish"].config, word_boundaries),
        "publish_incumbent": Candidate(incumbent),
        "fenced_on_incumbent": interleaved(incumbent, word_boundaries),
    }
    verification = rounds(
        verification_options, VERIFICATION_SEEDS, batches=7, replays=4
    )
    return {
        "shape": shape,
        "selected": {name: c.record() for name, c in selected.items()},
        "verification_options": {
            name: c.record() for name, c in verification_options.items()
        },
        "median_ms": {
            name: median(median(row["ms"][name]) for row in verification)
            for name in verification_options
        },
        "paired_change_pct": [
            100 * (ratio - 1)
            for ratio in paired_ratios(verification, "fenced", "publish")
        ],
        "verification": verification,
        "selection_options": {name: c.record() for name, c in options.items()},
        "selection": selection,
        "geometry_trials": first_log,
        "refinement_trials": second_log,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--work", type=Path, required=True, help="Offline FlyDSL cache directory"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--projection", choices=PROJECTIONS_TO_TEST, action="append")
    parser.add_argument("--m", type=int, nargs="+", choices=TILES, default=tuple(TILES))
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.cuda.get_device_properties(0)
    os.environ.update(
        FLYDSL_GPU_ARCH=device.gcnArchName.split(":")[0],
        FLYDSL_RUNTIME_CACHE_DIR=str(args.work.resolve()),
        FLYDSL_RUNTIME_ENABLE_CACHE="1",
    )
    lesson = runpy.run_path(str(INTERLEAVE))
    # Match the module name used by the offline compiler's cache signature.
    fused = SimpleNamespace(**runpy.run_path(str(LESSON)))
    choose = runpy.run_path(str(TUNING))["select_config"]
    bench = runpy.run_path(str(GRAPH_BENCH))
    checkpoint = json.loads((args.weights / "manifest.json").read_bytes())
    root = LESSON.parents[5]
    report = {
        "arch": device.gcnArchName,
        "gpu": device.name,
        "flydsl": version("flydsl"),
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "model": checkpoint["model"],
        "revision": checkpoint["revision"],
        "method": "Matched K32/K64 geometry screening followed by per-mode refinement, fresh selection, and four held-out seeds. Timed in-graph GPU events with shuffled paired batches. Full decoded reference and sign-flip graph replay validated each timed candidate.",
        "source_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__).resolve(),
                LESSON,
                INTERLEAVE,
                TUNING,
                GRAPH_BENCH,
            )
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
            for m in args.m:
                shape = (m, n, k)
                incumbent = fused.Config(**asdict(choose(shape)))
                case = tune_one(
                    fused,
                    lesson["_decode_word_boundaries"],
                    bench,
                    pool,
                    incumbent,
                    packed,
                    scales,
                    expected_for,
                    shape,
                )
                report["cases"].append({"projection": projection} | case)
                tmp = args.output.with_suffix(".tmp")
                tmp.write_text(json.dumps(report, indent=2) + "\n")
                tmp.replace(args.output)
                print(
                    projection,
                    shape,
                    case["median_ms"],
                    case["paired_change_pct"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
