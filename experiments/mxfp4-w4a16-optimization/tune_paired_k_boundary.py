"""Tune the paired-K WMMA boundary on and off on one Quark projection shape."""

import argparse
import hashlib
import json
import random
import runpy
from dataclasses import asdict, replace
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


def geometries(config, default, shape, width, aiter):
    m, n, k = shape
    base = replace(default, midpoint_boundary=False)
    candidates = [base]
    config_dir = aiter / "aiter/ops/flydsl/configs/gfx1151/gemm/gemm_mxfp4_w4a16"
    tuned = json.loads((config_dir / f"GEMM-MXFP4-W4A16-N={n}-K={k}.json").read_text())
    if f"M_EQ_{m}" in tuned:
        fields = dict(tuned[f"M_EQ_{m}"])
        fields.pop("right_in_registers")
        candidates.append(config(**(fields | {"stage_k": 32})))
    tiles = [
        (16, 64, 1, 1, True),
        (16, 128, 1, 2, True),
        (16, 128, 1, 4, True),
        (16, 256, 1, 4, True),
        (32, 64, 1, 1, True),
        (32, 128, 1, 4, False),
        (64, 64, 2, 2, False),
        (64, 128, 2, 2, False),
        (64, 256, 1, 4, False),
        (128, 128, 2, 2, False),
        (128, 128, 1, 4, False),
    ]
    for tm, tn, wm, wn, direct_a in tiles:
        if tm > max(32, 2 * m) or tn < width:
            continue
        for split in (1, 4) if m <= 64 else (1, 2):
            candidates.append(
                config(
                    group_tile_m=tm,
                    group_tile_n=tn,
                    waves_per_group_m=wm,
                    waves_per_group_n=wn,
                    left_in_registers=direct_a,
                    split_k=split,
                )
            )
    if width == 64:
        for tm in (16, 32):
            candidates.append(config(group_tile_m=tm, wave_groups_n=4, split_k=1))
    return candidates


def refine(config):
    return [
        *(replace(config, k_unroll=u) for u in (1, 2, 4)),
        *(replace(config, split_k=s) for s in (1, 2, 4)),
        replace(config, left_in_registers=not config.left_in_registers),
        replace(config, traversal_group_m=4 if config.traversal_group_m == 1 else 1),
        replace(config, b_lds_padding=8 if config.b_lds_padding == 0 else 0),
        replace(config, right_cache_modifier=0 if config.right_cache_modifier else 2),
    ]


def ratios(sample, name, baseline):
    return median(
        x / y for x, y in zip(sample["us"][name], sample["us"][baseline], strict=True)
    )


def run(args):
    torch.set_num_threads(4)
    path = QUANTIZED / "01-mxfp4-w4a16/05-paired-k-b-staging/solution.py"
    lesson = runpy.run_path(str(path))
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    m, width = args.m, args.pack_channels
    n, k = PROJECTIONS[args.projection]
    shape = m, n, k
    packed, scales, dense = inputs(args.weights, args.projection, n, k)
    expected = reference_for(dense.float())
    weights = lesson["prepare_paired_k_weights"](packed, scales, pack_channels=width)
    launch = lesson["matmul_mxfp4_paired_k"]
    default = lesson["default_config"](shape, width)
    configs, scores, trials = {}, {}, []

    def register(cfg):
        if cfg.name not in configs:
            configs[cfg.name] = cfg
        return cfg.name

    anchor = register(default)

    def screen(bases, stage, seed):
        rng = random.Random(seed)
        names = []
        for base in dict.fromkeys(bases):
            try:
                lesson["validate_config"](base, shape, width)
            except ValueError:
                continue
            for flag in (False, True):
                name = register(replace(base, midpoint_boundary=flag))
                if name not in scores and name != anchor and name not in names:
                    names.append(name)
        rng.shuffle(names)
        a = activation(m, k, seed).cuda()
        ref = expected(a)
        storage = torch.full((m * n + 16,), -99, device=a.device, dtype=a.dtype)
        out = storage[:-16].view(m, n)
        scores[anchor] = 1.0
        for start in range(0, len(names), 6):
            batch = [anchor, *names[start : start + 6]]
            rng.shuffle(batch)
            graphs = {}
            for name in batch:
                callback = partial(launch, a, weights, out=out, config=configs[name])
                graphs[name] = bench["capture"](
                    callback,
                    partial(weights.packed.bitwise_xor_, 0x88),
                    out,
                    storage[-16:],
                    ref,
                    2,
                )
            for _ in range(2):
                for graph in graphs.values():
                    graph.replay()
            torch.cuda.synchronize()
            _, ms, order = bench["measure"](graphs, 2, 5, 3, seed + start)
            del graph, graphs
            lesson["_workspace_for"].cache_clear()
            for name in batch:
                scores[name] = median(
                    x / y for x, y in zip(ms[name], ms[anchor], strict=True)
                )
            trials.append({"stage": stage, "seed": seed, "ms": ms, "orders": order})
        print(args.projection, m, width, stage, len(names), "new configs", flush=True)

    def top(flag, count):
        return sorted(
            (name for name in scores if configs[name].midpoint_boundary == flag),
            key=scores.get,
        )[:count]

    def compare(names, seeds):
        variants = {
            name: (launch, weights, configs[name]) for name in dict.fromkeys(names)
        }
        samples = []
        for seed in seeds:
            samples.append(measure_seed(bench, variants, expected, m, n, k, seed))
            lesson["_workspace_for"].cache_clear()
        return samples

    screen(
        geometries(lesson["Config"], default, shape, width, args.aiter),
        "geometry",
        2201,
    )
    leaders = [configs[name] for flag in (False, True) for name in top(flag, 2)]
    screen(
        [candidate for leader in leaders for candidate in refine(leader)],
        "refinement",
        2202,
    )
    # Each schedule tested on either side is also eligible on the other side.
    finalists = [
        register(replace(configs[name], midpoint_boundary=flag))
        for side in (False, True)
        for name in top(side, 2)
        for flag in (False, True)
    ]
    finalists = list(
        dict.fromkeys(
            [
                anchor,
                *finalists,
                register(
                    replace(default, midpoint_boundary=not default.midpoint_boundary)
                ),
            ]
        )
    )
    selection = compare(finalists, (2211, 2212, 2213))
    winning = {
        flag: min(
            (name for name in finalists if configs[name].midpoint_boundary == flag),
            key=lambda name: median(ratios(s, name, anchor) for s in selection),
        )
        for flag in (False, True)
    }
    off, on = winning[False], winning[True]
    verified = compare(
        [
            anchor,
            off,
            on,
            register(replace(configs[on], midpoint_boundary=False)),
            register(replace(configs[off], midpoint_boundary=True)),
        ],
        range(2231, 2236),
    )

    def changes(name, baseline):
        return [100 * (ratios(s, name, baseline) - 1) for s in verified]

    delta = changes(on, off)
    report = {
        "shape": shape,
        "projection": args.projection,
        "pack_channels": width,
        "gpu": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": str(torch.__version__),
        "flydsl": version("flydsl"),
        "kernel_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "checkpoint": json.loads((args.weights / "manifest.json").read_text())[
            "revision"
        ],
        "default": anchor,
        "configurations": {name: asdict(c) for name, c in configs.items()},
        "screen": trials,
        "selection": selection,
        "best_off": off,
        "best_on": on,
        "verification": verified,
        "us": {
            name: median(median(s["us"][name]) for s in verified)
            for name in verified[0]["us"]
        },
        "on_vs_off_percent": delta,
        "on_vs_default_percent": changes(on, anchor),
        "off_vs_default_percent": changes(off, anchor),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "VERIFIED",
        args.projection,
        m,
        width,
        round(report["us"][off], 1),
        round(report["us"][on], 1),
        [round(x, 2) for x in delta],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--aiter", required=True, type=Path)
    parser.add_argument("--projection", choices=PROJECTIONS, required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--pack-channels", type=int, choices=(64, 128), default=64)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
