"""Compare the PR-pruned search on lesson 04 and boundary-on lesson 05 for one M."""

import argparse
import hashlib
import json
import multiprocessing
import os
import random
import runpy
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch
from benchmark_paired_k_lesson import measure_seed
from benchmark_qwen38_vllm import (
    PROJECTIONS,
    QUANTIZED,
    activation,
    inputs,
    reference_for,
)
from pruned_paired_build import LESSON_PATHS, prebuild
from pruned_paired_space import phases

BRIDGES = {4: "matmul_mxfp4_channel_packed", 5: "matmul_mxfp4_paired_k"}
RESULTS = Path(__file__).resolve().parent / "results"


def key(config):
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def prepare_worker():
    os.environ.update(COMPILE_ONLY="1", FLYDSL_RUNTIME_RUN_ONLY="0")
    torch.set_num_threads(1)


def build_one(job):
    lesson, shape, width, cfg = job
    result = prebuild(lesson, shape, width, cfg)
    return None if result["ok"] else result["error"]


def incumbents(shape, projection, aiter):
    """Keep explicitly labelled out-of-space controls for the best-known comparison."""
    m, n, k = shape
    rows = json.loads(
        (RESULTS / "tuned-paired-k-vs-channel-packed-gfx1151.json").read_text()
    )["rows"]
    row = next(
        r for r in rows if r["projection"] == projection and r["shape"] == list(shape)
    )
    controls = {"04": [row["configs"][row["selected04"]]]}
    prdir = aiter / "aiter/ops/flydsl/configs/gfx1151/gemm/gemm_mxfp4_w4a16"
    pr = json.loads((prdir / f"GEMM-MXFP4-W4A16-N={n}-K={k}.json").read_text())
    if f"M_EQ_{m}" in pr:
        controls["04"].append(pr[f"M_EQ_{m}"])
    for width in (64, 128):
        if (tag := f"05_{width}_on") in row["configs"]:
            controls[f"05p{width}"] = [row["configs"][tag]]
    return controls


def cache_release(module, bridge):
    module["_workspace_for"].cache_clear()
    fn = module["_launch_" + bridge]
    for attr in ("_mem_cache", "_call_state_cache"):
        getattr(fn, attr, {}).clear()
    fn._last_compiled = None
    if fn.cache_manager:
        fn.cache_manager.memory_cache.clear()


def screen(graph_bench, launch, a, weights, cfg, out, sentinel, expected):
    graph = graph_bench["capture"](
        partial(launch, a, weights, out=out, config=cfg),
        partial(weights.packed.bitwise_xor_, 0x88),
        out,
        sentinel,
        expected,
        2,
    )
    graph.replay()
    torch.cuda.synchronize()
    _, times, _ = graph_bench["measure"]({"candidate": graph}, 2, 3, 3, 3127)
    return [v * 1000 for v in times["candidate"]]


def selection_score(samples, anchor, name):
    return median(
        median(
            x / y for x, y in zip(sample["us"][name], sample["us"][anchor], strict=True)
        )
        for sample in samples
    )


def run(args):
    m = args.m
    n, k = PROJECTIONS[args.projection]
    shape = (m, n, k)
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if arch.split(":")[0] != "gfx1151":
        raise ValueError(f"This PR comparison targets gfx1151, found {arch}")
    directory = args.work / f"{args.projection}-{m}"
    directory.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        FLYDSL_GPU_ARCH="gfx1151",
        FLYDSL_RUNTIME_ENABLE_CACHE="1",
        FLYDSL_RUNTIME_CACHE_DIR=str(directory.resolve() / "cache"),
        FLYDSL_RUNTIME_RUN_ONLY="1",
    )
    torch.set_num_threads(4)
    paths = LESSON_PATHS
    modules = {i: runpy.run_path(str(path)) for i, path in paths.items()}
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    packed, scales, dense = inputs(args.weights, args.projection, n, k)
    expected_for = reference_for(dense.float())
    a = activation(m, k, 3127).cuda()
    expected = expected_for(a)
    store = torch.full((m * n + 16,), -99, dtype=a.dtype, device=a.device)
    out = store[:-16].view(m, n)
    controls = incumbents(shape, args.projection, args.aiter)
    metadata = {
        "projection": args.projection,
        "shape": shape,
        "arch": arch,
        "gpu": torch.cuda.get_device_name(),
        "pr_commit": subprocess.check_output(
            ["git", "-C", str(args.aiter), "rev-parse", "HEAD"], text=True
        ).strip(),
        "checkpoint": json.loads((args.weights / "manifest.json").read_text())[
            "revision"
        ],
        "flydsl": version("flydsl"),
        "torch": str(torch.__version__),
        "source_sha256": {
            str(i): hashlib.sha256(p.read_bytes()).hexdigest() for i, p in paths.items()
        },
    }
    signature = directory / "metadata.json"
    encoded = json.dumps(metadata, indent=2) + "\n"
    if signature.exists() and signature.read_text() != encoded:
        raise ValueError(f"Checkpoint identity changed: {directory}")
    signature.write_text(encoded)
    variants = {}
    saved = {}
    route_rows = {}
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=prepare_worker,
    ) as pool:
        for route, extra in controls.items():
            lesson = 4 if route == "04" else 5
            width = 128 if route == "05p128" else 64
            module = modules[lesson]
            bridge = BRIDGES[lesson]
            launch = module[bridge]
            w = (
                module["prepare_channel_packed_weights"](packed, scales)
                if lesson == 4
                else module["prepare_paired_k_weights"](
                    packed, scales, pack_channels=width
                )
            )
            history = {}
            journal = directory / (route + ".jsonl")
            records = {}
            if journal.exists():
                for line in journal.read_text().splitlines():
                    record = json.loads(line)
                    records[key(record["config"])] = record
            strict = set()
            sizes = {}
            for phase, candidates in phases(
                args.aiter, shape, lesson, width, history, module
            ):
                by_config = {key(cfg): (pr, cfg) for pr, cfg in candidates}
                strict.update(by_config)
                sizes[phase] = len(by_config)
                pending = [v for name, v in by_config.items() if name not in records]
                random.Random(3127).shuffle(pending)
                print(
                    m, route, phase, len(by_config), "pending", len(pending), flush=True
                )
                with journal.open("a", buffering=1) as log:
                    for start in range(0, len(pending), args.batch):
                        batch = pending[start : start + args.batch]
                        failures = list(
                            pool.map(
                                build_one,
                                [(lesson, shape, width, cfg) for _, cfg in batch],
                            )
                        )
                        for (_, cfg), error in zip(batch, failures, strict=True):
                            if error:
                                result = {"compile_error": error[:600]}
                            else:
                                try:
                                    times = screen(
                                        bench,
                                        launch,
                                        a,
                                        w,
                                        module["Config"](**cfg),
                                        out,
                                        store[-16:],
                                        expected,
                                    )
                                    result = {"us": times}
                                except AssertionError as error:
                                    result = {"incorrect": str(error)[:600]}
                            record = {"phase": phase, "config": cfg, **result}
                            records[key(cfg)] = record
                            log.write(json.dumps(record, separators=(",", ":")) + "\n")
                        cache_release(module, bridge)
                        print(
                            m,
                            route,
                            phase,
                            min(start + len(batch), len(pending)),
                            "/",
                            len(pending),
                            flush=True,
                        )
                for name, (pr, cfg) in by_config.items():
                    history[pr] = (
                        median(records[name]["us"]) if "us" in records[name] else None
                    )
            eligible = [name for name in strict if "us" in records[name]]
            leaders = sorted(
                eligible, key=lambda name: (median(records[name]["us"]), name)
            )[:5]
            strict_names = []
            candidates = {}
            for name in leaders:
                cfg = module["Config"](**records[name]["config"])
                candidates[cfg.name] = cfg
                strict_names.append(cfg.name)
            for fields in extra:
                cfg = module["Config"](**fields)
                candidates[cfg.name] = cfg
                if key(asdict(cfg)) in eligible and cfg.name not in strict_names:
                    strict_names.append(cfg.name)
            failures = list(
                pool.map(
                    build_one,
                    [
                        (lesson, shape, width, asdict(cfg))
                        for cfg in candidates.values()
                    ],
                )
            )
            if any(failures):
                raise RuntimeError(f"Finalist failed to build: {failures}")
            options = {name: (launch, w, cfg) for name, cfg in candidates.items()}
            selection = []
            for seed in (3201, 3202, 3203):
                selection.append(
                    measure_seed(bench, options, expected_for, m, n, k, seed)
                )
                module["_workspace_for"].cache_clear()
            anchor = strict_names[0]

            winners = {
                "strict": min(
                    strict_names, key=partial(selection_score, selection, anchor)
                ),
                "best_known": min(
                    options, key=partial(selection_score, selection, anchor)
                ),
            }
            for category, name in winners.items():
                variants[(route, name)] = options[name]
            saved[route] = winners
            route_rows[route] = {
                "phase_counts": sizes,
                "unique": len(strict),
                "correct": len(eligible),
                "shortlist": {name: asdict(cfg) for name, cfg in candidates.items()},
                "selection": selection,
                "winners": winners,
            }
    unique = {f"{route}_{name}": variant for (route, name), variant in variants.items()}
    verified = []
    for seed in (3301, 3302, 3303, 3304, 3305):
        verified.append(measure_seed(bench, unique, expected_for, m, n, k, seed))
        for module in modules.values():
            module["_workspace_for"].cache_clear()
    final = {}
    for category in ("strict", "best_known"):
        winner = {
            route: route + "_" + winners[category] for route, winners in saved.items()
        }
        final[category] = {
            route: {
                "us": median(median(s["us"][name]) for s in verified),
                "paired_change_percent": [
                    median(
                        100 * (x / y - 1)
                        for x, y in zip(
                            s["us"][name], s["us"][winner["04"]], strict=True
                        )
                    )
                    for s in verified
                ],
            }
            for route, name in winner.items()
        }
    report = metadata | {"routes": route_rows, "verification": verified, "final": final}
    (directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print("FINISHED", args.projection, m, final, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--aiter", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--projection", choices=("mlp_down", "mlp_gate_up"), required=True
    )
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--batch", type=int, default=72)
    run(parser.parse_args())
