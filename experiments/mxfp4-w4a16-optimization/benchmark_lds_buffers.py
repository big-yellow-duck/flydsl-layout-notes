"""Compare two LDS slots with the repacked MXFP4 W4A16 baseline on Quark weights."""

import argparse
import hashlib
import json
import runpy
import statistics
import sys
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_qwen38_vllm import (
    PROJECTIONS,
    QUANTIZED,
    activation,
    inputs,
    reference_for,
)
from tune_lesson06_repack import candidates

RESULTS = Path(__file__).resolve().parent / "results"
LESSONS = QUANTIZED / "mxfp4/rdna3/w4a16"
HELD_OUT_SEEDS = (7111, 7112, 7113)


def measure(bench, routes, expected, seed, *, batches, replays):
    m, n = expected.shape
    storage = expected.new_full((m * n + 16,), -99)
    out = storage[:-16].view(m, n)
    graphs, events = {}, {}
    for name, (launch, words, scales) in routes.items():
        events[name] = bench["graph_timing_events"]()
        graphs[name] = bench["capture"](
            partial(launch, out=out),
            partial(words.bitwise_xor_, 0x88),
            out,
            storage[-16:],
            expected,
            1,
            events=events[name],
            input_checks=(
                (partial(scales.add_, 1), partial(scales.sub_, 1), 2 * expected),
            ),
        )
        assert (out.float() - expected.float()).norm() < 0.005 * expected.float().norm()
    for _ in range(2):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    medians, samples, order = bench["measure"](
        graphs, 1, batches, replays, seed, events=events
    )
    return {"seed": seed, "median_ms": medians, "samples_ms": samples, "order": order}


def forward_route(lesson, a, prepared, config):
    return (
        partial(lesson["matmul_mxfp4_repacked"], a, prepared, config=config),
        prepared.words,
        prepared.scales,
    )


def checkpoint_route(lesson, a, packed, scales, config):
    def launch(*, out):
        prepared = lesson["repack_mxfp4_weights"](packed, scales)
        return lesson["matmul_mxfp4_repacked"](a, prepared, config=config, out=out)

    return launch, packed, scales


def retune_candidates(lesson, case, previous, baseline):
    previous_configs = candidates(lesson, previous)
    ranked = sorted(
        case["finalists_ms"],
        key=lambda name: statistics.median(case["finalists_ms"][name]),
    )
    alternatives = [
        baseline,
        replace(baseline, stage_k=32),
        replace(baseline, stage_k=64),
        *(previous_configs[name] for name in ranked[:3]),
    ]
    legal = {}
    for config in dict.fromkeys(alternatives):
        for buffers in (1, 2):
            cfg = replace(config, lds_buffers=buffers)
            try:
                lesson["validate_config"](cfg, case["shape"])
            except ValueError:
                continue
            legal[cfg.name] = cfg
    return legal


def paired_ratios(rounds, candidate, baseline):
    return [
        statistics.median(
            elapsed / control
            for elapsed, control in zip(
                row["samples_ms"][candidate], row["samples_ms"][baseline], strict=True
            )
        )
        for row in rounds
    ]


def run_case(bench, lessons, case, previous, packed, scales, reference, phase):
    legacy, lesson = lessons
    shape = case["shape"]
    m, _, k = shape
    prior_config = legacy["Config"](**case["config"])
    baseline = lesson["Config"](**case["config"])
    two_slots = replace(baseline, lds_buffers=2)
    prepared = lesson["repack_mxfp4_weights"](packed, scales)
    # Both lessons read the very same prepared storage.
    legacy_prepared = legacy["RepackedWeights"](prepared.words, prepared.scales)
    configs = {"one": baseline}
    eligible = two_slots.lds_bytes <= 65536
    if phase == "matched" and eligible:
        configs["two"] = two_slots
    row = {
        "projection": case["projection"],
        "shape": shape,
        "baseline": asdict(baseline),
        "matched_two_slot_bytes": two_slots.lds_bytes,
    }
    if phase == "retune":
        pool = retune_candidates(lesson, case, previous, baseline)
        a = activation(m, k, 7101).cuda()
        screen = measure(
            bench,
            {
                label: forward_route(lesson, a, prepared, cfg)
                for label, cfg in pool.items()
            },
            reference(a),
            7101,
            batches=5,
            replays=2,
        )
        for buffers, label in ((1, "tuned_one"), (2, "tuned_two")):
            names = [name for name, cfg in pool.items() if cfg.lds_buffers == buffers]
            if names:
                configs[label] = pool[min(names, key=screen["median_ms"].get)]
        if "tuned_two" in configs:
            configs["paired_one"] = replace(configs["tuned_two"], lds_buffers=1)
        row["screen"] = screen
        row["candidates"] = {name: asdict(cfg) for name, cfg in pool.items()}

    rounds = []
    for seed in HELD_OUT_SEEDS:
        a = activation(m, k, seed).cuda()
        routes = {"lesson06": forward_route(legacy, a, legacy_prepared, prior_config)}
        routes.update(
            (name, forward_route(lesson, a, prepared, cfg))
            for name, cfg in configs.items()
        )
        if phase == "retune" and "tuned_two" in configs:
            routes["lesson06_full"] = checkpoint_route(
                legacy, a, packed, scales, prior_config
            )
            routes["tuned_two_full"] = checkpoint_route(
                lesson, a, packed, scales, configs["tuned_two"]
            )
        rounds.append(measure(bench, routes, reference(a), seed, batches=9, replays=3))
    row["configs"] = {name: asdict(cfg) for name, cfg in configs.items()}
    row["rounds"] = rounds
    row["median_ms"] = {
        name: statistics.median(r["median_ms"][name] for r in rounds)
        for name in rounds[0]["median_ms"]
    }
    for label in ("two", "tuned_two"):
        if label in configs:
            controls = (
                ("one", "lesson06")
                if label == "two"
                else (
                    "paired_one",
                    "tuned_one",
                    "lesson06",
                )
            )
            row["two_slot_ratios"] = {
                name: paired_ratios(rounds, label, name) for name in controls
            }
            # Select a second slot only when the gain exceeds 1% in every round.
            if all(max(ratios) < 0.99 for ratios in row["two_slot_ratios"].values()):
                row["selected"] = asdict(configs[label])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("matched", "retune"))
    parser.add_argument("--rows", nargs="+", type=int, help="Run only these M values")
    args = parser.parse_args()
    torch.set_num_threads(8)
    lesson_paths = [
        LESSONS / folder / "solution.py"
        for folder in ("06-repacked-weights", "07-double-buffered-lds")
    ]
    lessons = tuple(runpy.run_path(str(path)) for path in lesson_paths)
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    tuning = json.loads((RESULTS / "lesson06-tuned-gfx1151.json").read_text())
    prior = json.loads(
        (RESULTS / "lesson05-vs-aiter-full-graph-gfx1151.json").read_text()
    )
    previous = {tuple(case["shape"]): case for case in prior["cases"]}
    gpu = torch.cuda.get_device_properties(0)
    report = {
        "phase": args.phase,
        "device": gpu.name,
        "arch": gpu.gcnArchName,
        "multiprocessors": gpu.multi_processor_count,
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "checkpoint_revision": prior["revision"],
        "weight_sha256": prior["weight_sha256"],
        "lesson_sha256": {
            path.parent.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in lesson_paths
        },
        "cases": [],
    }
    for projection in ("mlp_down", "mlp_gate_up"):
        n, k = PROJECTIONS[projection]
        for kind, digest in prior["weight_sha256"][projection].items():
            data_file = args.weights / f"{projection}.{kind}.u8"
            assert hashlib.sha256(data_file.read_bytes()).hexdigest() == digest
        packed, scales, dense = inputs(args.weights, projection, n, k)
        assert scales.max().item() < 254
        reference = reference_for(dense.float())
        del dense
        for case in tuning["cases"]:
            if case["projection"] != projection:
                continue
            shape = case["shape"]
            if args.rows and shape[0] not in args.rows:
                continue
            print(
                f"{args.phase} {projection} M={shape[0]}", file=sys.stderr, flush=True
            )
            row = run_case(
                bench,
                lessons,
                case,
                previous[tuple(shape)],
                packed,
                scales,
                reference,
                args.phase,
            )
            report["cases"].append(row)
            print(row["median_ms"], file=sys.stderr, flush=True)
            for lesson in lessons:
                lesson["_workspace_for"].cache_clear()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
