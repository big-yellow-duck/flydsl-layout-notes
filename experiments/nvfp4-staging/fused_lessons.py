"""Measure each fused lesson at the tile geometry selected by lesson 04."""

import argparse
import ctypes
import json
import runpy
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch
from benchmark import (
    NV,
    decoder,
    fmt,
    graph,
    historical_repacked,
    prep_time,
    profiler_control,
    tuned,
)

lds = runpy.run_path(str(NV / "05-lds-bank-conflicts/solution.py"))
repacked = historical_repacked()
MODES = ("baseline", "padding", "padding_swizzle")


def run(args):
    roctx = None
    if args.profile:
        roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so")
        profiler_control(roctx, False)
    historical_lds = (
        json.loads(args.lesson05_table.read_text()) if args.lesson05_table else {}
    )
    torch.manual_seed(args.seed)
    report = {
        "seed": args.seed,
        "gpu": torch.cuda.get_device_properties(0).gcnArchName,
        "cases": [],
    }
    fwd = repacked["matmul_nvfp4_repacked"]
    repack = repacked["repack_nvfp4_weights"]
    for projection in ("down", "gate"):
        prefix = f"model.language_model.layers.0.mlp.{projection}_proj"
        w, s, divisor = fmt["checkpoint_inputs"](args.checkpoint, prefix)
        n, half_k = w.shape
        k = 2 * half_k
        weights = repack(w, s)
        prepare_ms = prep_time(partial(repack, w, s))
        ref = fmt["reference"](decoder, w, s, divisor, k, True)
        for m in (1, 16, 32, 64, 128, 256, 512):
            cfg = tuned["select_config"]((m, n, k))
            if cfg is None:
                continue
            geom = asdict(cfg)
            if geom.pop("right_in_registers"):
                raise ValueError("The LDS comparison requires staged B")
            a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            reference = torch.mm(a, ref.T)
            storage = torch.full((m * n + 16,), -99, device="cuda", dtype=a.dtype)
            out, guard = storage[:-16].view(m, n), storage[-16:]
            kw = {"out": out, "scale_is_divisor": True}
            native_flip = partial(w.bitwise_xor_, 0x88)
            pair_flip = partial(weights.packed.bitwise_xor_, 0x88)
            launches = {
                "04": (
                    partial(tuned["matmul_nvfp4_tiled"], a, w, s, divisor, **kw),
                    native_flip,
                )
            }
            if args.confirm:
                cfg05 = (
                    lds["Config"](**historical_lds[f"{m},{n},{k}"])
                    if historical_lds
                    else None
                )
                launches["05"] = (
                    partial(
                        lds["matmul_nvfp4_padded_lds"],
                        a,
                        w,
                        s,
                        divisor,
                        config=cfg05,
                        **kw,
                    ),
                    native_flip,
                )
                launches["06"] = (partial(fwd, a, weights, divisor, **kw), pair_flip)

                def from_checkpoint(a=a, w=w, s=s, divisor=divisor, kw=kw):
                    return fwd(a, repack(w, s), divisor, **kw)

                launches["06_with_repack"] = (from_checkpoint, native_flip)
            else:
                for mode in MODES:
                    checkpoint_cfg = lds["Config"](**geom, b_lds_mode=mode)
                    pair_cfg = repacked["Config"](**geom, b_lds_mode=mode)
                    launches[f"05_{mode}"] = (
                        partial(
                            lds["matmul_nvfp4_padded_lds"],
                            a,
                            w,
                            s,
                            divisor,
                            config=checkpoint_cfg,
                            **kw,
                        ),
                        native_flip,
                    )
                    launches[f"06_{mode}"] = (
                        partial(fwd, a, weights, divisor, config=pair_cfg, **kw),
                        pair_flip,
                    )
            if roctx is not None:
                for label, (launch, _) in launches.items():
                    launch()
                    torch.cuda.synchronize()
                    profiler_control(roctx, True)
                    try:
                        for repeat in range(3):
                            roctx.roctxRangePushA(
                                f"{projection}_m{m}_{label}_r{repeat}".encode()
                            )
                            try:
                                launch()
                                torch.cuda.synchronize()
                            finally:
                                roctx.roctxRangePop()
                    finally:
                        profiler_control(roctx, False)
                continue
            events, graphs = {}, {}
            for label, (launch, flip) in launches.items():
                events[label] = graph["graph_timing_events"]()
                graphs[label] = graph["capture"](
                    launch, flip, out, guard, reference, 1, events=events[label]
                )
            medians, samples, _ = graph["measure"](
                graphs, 1, 7, 3, args.seed + m, events=events
            )
            report["cases"].append(
                {
                    "projection": projection,
                    "shape": [m, n, k],
                    "geometry": geom,
                    "preparation_ms": prepare_ms,
                    "median_ms": medians,
                    "samples_ms": samples,
                }
            )
            print(projection, m, medians, flush=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=715)
    parser.add_argument(
        "--lesson05-table",
        type=Path,
        help="Use an archived lesson 05 schedule for confirmation",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--confirm", action="store_true")
    mode.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.lesson05_table and not args.confirm:
        parser.error("--lesson05-table applies to --confirm")
    if not args.profile and args.output is None:
        parser.error("--output is required for timing runs")
    with torch.inference_mode():
        run(args)
