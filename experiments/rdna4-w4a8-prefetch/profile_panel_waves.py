"""Measure lesson 12 panel ownership at matched geometry, or emit ROCTx counter regions."""

import argparse
import ctypes
import json
import random
import runpy
import sys
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import torch

BASE = (
    Path(__file__).resolve().parents[2]
    / "lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8"
)
lesson = runpy.run_path(str(BASE / "12-panel-waves/solution.py"))
bench = runpy.run_path(str(BASE / "06-repacked-weights/compare_pr1374.py"))


def profile(roctx, launches, flush, x, xs, prefix, rounds, seed):
    order = [(mode, regime) for mode in launches for regime in ("hot", "evicted")]
    rng = random.Random(seed)
    for _ in range(rounds):
        rng.shuffle(order)
        for mode, regime in order:
            launch = launches[mode]
            if regime == "hot":
                launch()
            else:
                flush.sum(dtype=torch.int32)
                x.view(torch.uint8).sum(dtype=torch.int32)
                xs.sum()
            torch.cuda.synchronize()
            roctx.roctxProfilerResume(0)
            roctx.roctxRangePushA(f"{prefix}_{mode}_{regime}".encode())
            try:
                launch()
                torch.cuda.synchronize()
            finally:
                roctx.roctxRangePop()
                roctx.roctxProfilerPause(0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--projection", choices=bench["PROJECTIONS"], required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--flydsl-src", type=Path, required=True)
    p.add_argument("--m", type=int, nargs="+", default=[64, 256, 1024])
    p.add_argument("--rounds", type=int, required=True)
    p.add_argument("--seed", type=int, default=8519)
    p.add_argument(
        "--configs", type=Path, help="Replay a saved panel-profile geometry table"
    )
    p.add_argument("--profile", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if not args.profile and args.output is None:
        p.error("timing requires --output")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, str(args.flydsl_src.resolve()))
    perf = runpy.run_path(str(args.flydsl_src / "tests/perf/bench_rdna4_mxfp4.py"))
    roctx = None
    if args.profile:
        roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so")
        roctx.roctxProfilerPause(0)
    n, k = bench["PROJECTIONS"][args.projection]
    packed, scales, hashes = bench["load_weights"](args.weights, args.projection)
    weights = lesson["prepare_lane_weights"](packed, scales)
    assert weights.folded
    flush = torch.ones(256 * 1024**2, device="cuda", dtype=torch.uint8)
    cols = torch.linspace(0, n - 1, 64, device="cuda").long()
    dense = bench["decode_rows"](packed[cols], scales[cols])
    report = {
        "projection": args.projection,
        "gpu": torch.cuda.get_device_name(),
        "weights": hashes,
        "seed": args.seed,
        "rounds": args.rounds,
        "cases": [],
    }
    configs = lesson["measured_configs"]()
    if args.configs:
        cases = json.loads(args.configs.read_text())["cases"]
        configs = {
            tuple(case["shape"]): lesson["Config"](**case["config"]) for case in cases
        }
    for m in args.m:
        base = configs[m, n, k]
        x = torch.randn(
            (m, k),
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(args.seed),
        ).to(torch.float8_e4m3fn)
        expected = (x.float() @ dense.T).bfloat16().float()
        xs = torch.ones(m, device="cuda")
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        for route, right in (("hybrid", False), ("register", True)):
            cfg = replace(base, left_in_registers=True, right_in_registers=right)
            launches = {
                mode: partial(
                    lesson["matmul_mxfp4_lanes"],
                    x,
                    weights,
                    out=out,
                    config=replace(cfg, panel_waves=flag),
                )
                for mode, flag in (("off", False), ("on", True))
            }
            a = launches["off"]().clone()
            b = launches["on"]()
            assert torch.equal(a.view(torch.int16), b.view(torch.int16))
            perf["check"](b[:, cols], expected)
            prefix = f"{args.projection}_m{m}_{route}"
            print(prefix, flush=True)
            if args.profile:
                profile(roctx, launches, flush, x, xs, prefix, args.rounds, args.seed)
            else:
                samples = bench["paired"](
                    launches,
                    dict.fromkeys(launches, expected),
                    x,
                    cols,
                    out,
                    flush,
                    xs,
                    perf,
                    args.rounds,
                    args.seed,
                )
                geometry = asdict(cfg)
                del geometry["panel_waves"]
                report["cases"].append(
                    {
                        "label": prefix,
                        "shape": [m, n, k],
                        "geometry": geometry,
                        "us": samples,
                    }
                )
                args.output.write_text(json.dumps(report) + "\n")
            torch.cuda.synchronize()
            lesson["_workspace_for"].cache_clear()


if __name__ == "__main__":
    main()
