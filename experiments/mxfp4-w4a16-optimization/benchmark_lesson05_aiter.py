"""Tune the lesson on checkpoint inputs and replay the complete W4A16 operators."""

import argparse
import hashlib
import json
import random
import runpy
import subprocess
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch
from aiter.ops.flydsl import gemm_mxfp4_w4a16 as pr
from benchmark_qwen38_vllm import (
    PROJECTIONS,
    QUANTIZED,
    activation,
    inputs,
    reference_for,
)

RESULTS = Path(__file__).resolve().parent / "results"
LESSON = QUANTIZED / "mxfp4/rdna3/w4a16/05-lds-bank-conflicts/solution.py"
MODES = ("baseline", "padding", "padding_swizzle")
TUNE_SEED = 4701
TEST_SEEDS = (4801, 4802, 4803)


def candidates(lesson, case, pr_config):
    config = lesson["Config"]
    schedules = [config(), config(**asdict(pr_config))]
    schedules.extend(config(**knobs) for knobs in case["configs"].values())
    variants = {}
    for schedule in schedules:
        if schedule.right_in_registers:
            continue
        for mode in MODES:
            cfg = replace(schedule, b_lds_mode=mode)
            try:
                lesson["validate_config"](cfg, case["shape"])
            except ValueError:
                continue
            variants[cfg.name] = cfg
    return variants


def graphs_for(bench, launches, a, packed, scales, expected, n):
    graphs, events = {}, {}
    m = len(a)
    storage = torch.full((m * n + 16,), -99, device=a.device, dtype=a.dtype)
    out = storage[:-16].view(m, n)
    for name, launch in launches.items():
        events[name] = bench["graph_timing_events"]()
        graphs[name] = bench["capture"](
            partial(launch, out=out),
            partial(packed.bitwise_xor_, 0x88),
            out,
            storage[-16:],
            expected,
            1,
            events=events[name],
            input_checks=(
                (partial(scales.add_, 1), partial(scales.sub_, 1), expected * 2),
            ),
        )
        # Check checkpoint-scale signals even when individual values are small.
        packed.bitwise_xor_(0x88)
        scales.add_(1)
        try:
            out.fill_(float("nan"))
            graphs[name].replay()
            relative_error = (out.float() + 2 * expected.float()).norm() / (
                2 * expected.float().norm()
            )
            assert relative_error.item() < 0.005, (name, relative_error.item())
        finally:
            scales.sub_(1)
            packed.bitwise_xor_(0x88)
    for _ in range(3):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    return graphs, events, storage


def tune(lesson, bench, packed, scales, reference, case, pr_config):
    m, n, k = case["shape"]
    a = activation(m, k, TUNE_SEED).cuda()
    configs = candidates(lesson, case, pr_config)
    names = list(configs)
    random.Random(TUNE_SEED).shuffle(names)
    launches = {
        name: partial(
            lesson["matmul_mxfp4_padded_lds"], a, packed, scales, config=configs[name]
        )
        for name in names
    }
    graphs, events, _storage = graphs_for(
        bench, launches, a, packed, scales, reference(a), n
    )
    medians, samples, _ = bench["measure"](graphs, 1, 5, 2, TUNE_SEED, events=events)
    winner = min(medians, key=medians.get)
    trials = {
        name: {"config": asdict(cfg), "samples_ms": samples[name]}
        for name, cfg in configs.items()
    }
    return configs[winner], trials


def compare(lesson, bench, packed, scales, reference, shape, config):
    m, n, k = shape
    rounds = []
    prepared = pr.prepare_gemm_mxfp4_w4a16_weight(packed, scales)
    for seed in TEST_SEEDS:
        a = activation(m, k, seed).cuda()
        expected = reference(a)

        def full_pr(a=a, *, out):
            weights = pr.prepare_gemm_mxfp4_w4a16_weight(packed, scales)
            return pr.flydsl_gemm_mxfp4_w4a16(a, weights, out=out)

        graphs, events, _storage = graphs_for(
            bench,
            {
                "lesson": partial(
                    lesson["matmul_mxfp4_padded_lds"], a, packed, scales, config=config
                ),
                "pr_full": full_pr,
            },
            a,
            packed,
            scales,
            expected,
            n,
        )
        # The reuse control reads a different pair of physical input buffers.
        reuse_graphs, reuse_events, _reuse_storage = graphs_for(
            bench,
            {"pr_reuse": partial(pr.flydsl_gemm_mxfp4_w4a16, a, prepared)},
            a,
            prepared.packed,
            prepared.scales,
            expected,
            n,
        )
        graphs.update(reuse_graphs)
        events.update(reuse_events)
        medians, samples, orders = bench["measure"](
            graphs, 1, 7, 3, seed, events=events
        )
        rounds.append({"seed": seed, "samples_ms": samples, "order": orders})
        print(
            shape, seed, {key: round(ms, 3) for key, ms in medians.items()}, flush=True
        )
    return rounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--m",
        nargs="+",
        type=int,
        default=[1, 16, 32, 64, 128, 256, 512, 513, 768, 1024, 2048],
    )
    args = parser.parse_args()
    torch.set_num_threads(8)
    gpu = torch.cuda.get_device_properties(0)
    arch = gpu.gcnArchName.split(":")[0]
    cus = pr.get_cu_num_device(0)
    lesson = runpy.run_path(str(LESSON))
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    space = json.loads((RESULTS / "lesson04-lds-gfx1151.json").read_bytes())
    provenance = json.loads(
        (RESULTS / "aiter-pr8835-9de41aa-gfx1151.json").read_bytes()
    )["runs"]
    report = {
        "device": gpu.name,
        "arch": arch,
        "cus": cus,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": version("flydsl"),
        "aiter_commit": subprocess.check_output(
            ["git", "-C", str(Path(pr.__file__).parent), "rev-parse", "HEAD"], text=True
        ).strip(),
        "lesson_sha256": hashlib.sha256(LESSON.read_bytes()).hexdigest(),
        "checkpoint": provenance["down"]["checkpoint"],
        "revision": provenance["down"]["checkpoint_revision"],
        "weight_sha256": {},
        "tune_seed": TUNE_SEED,
        "cases": [],
    }
    for projection, label in (("mlp_down", "down"), ("mlp_gate_up", "gate")):
        hashes = {
            key: hashlib.sha256(
                (args.weights / f"{projection}.{key}.u8").read_bytes()
            ).hexdigest()
            for key in ("weight", "weight_scale")
        }
        assert hashes == provenance[label]["weight_sha256"], (
            "Unexpected checkpoint bytes"
        )
        report["weight_sha256"][projection] = hashes
        n, k = PROJECTIONS[projection]
        packed, scales, dense = inputs(args.weights, projection, n, k)
        assert scales.max().item() < 254
        reference = reference_for(dense.float())
        del dense
        for m in args.m:
            case = next(
                c
                for c in space["cases"]
                if c["projection"] == projection and c["shape"][0] == m
            )
            pr_config = pr.select_mxfp4_w4a16_config(arch, m, n, k, cus)
            print("Tuning", projection, m, flush=True)
            winner, trials = tune(
                lesson, bench, packed, scales, reference, case, pr_config
            )
            rounds = compare(
                lesson, bench, packed, scales, reference, case["shape"], winner
            )
            ms = {
                key: median(median(r["samples_ms"][key]) for r in rounds)
                for key in rounds[0]["samples_ms"]
            }
            report["cases"].append(
                {
                    "projection": projection,
                    "shape": case["shape"],
                    "winner": winner.name,
                    "trials": trials,
                    "pr_config": asdict(pr_config),
                    "rounds": rounds,
                    "median_ms": ms,
                }
            )
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            lesson["_workspace_for"].cache_clear()


if __name__ == "__main__":
    main()
