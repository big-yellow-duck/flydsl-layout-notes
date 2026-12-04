"""Profile and hand-tune the GDN B/A M=1024 prepared W4A8 forward against PR 1374."""

import argparse
import ctypes
import json
import os
import runpy
import subprocess
import sys
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import torch
from profile_panel_waves import profile
from tune_pr_shapes import HERE, LESSON, atomic_json
from verify_pr_deployment import checkpoint_tensor

M, N, K = 1024, 96, 5120


def candidates(base):
    """Include one-axis controls, upstream geometry, and tiles for an N=96 output."""
    configs = {"deployed": base, "split1": replace(base, split_k=1)}
    matched = replace(
        base,
        group_tile_m=64,
        stage_k=256,
        waves_per_group_n=1,
        split_k=1,
        k_unroll=1,
        b_lds_layout="padding",
    )
    configs["pr_geometry"] = matched
    for tm, tn, wm, wn in (
        (64, 32, 4, 1),
        (64, 32, 4, 2),
        (32, 32, 2, 2),
        (32, 32, 2, 1),
        (32, 48, 2, 1),
        (16, 48, 1, 1),
        (16, 96, 1, 2),
        (32, 96, 2, 2),
        (32, 96, 2, 1),
        (16, 96, 1, 1),
        (64, 16, 4, 1),
        (64, 48, 4, 1),
        (32, 16, 2, 1),
        (16, 32, 1, 2),
        (16, 32, 1, 1),
    ):
        for stage in (128, 256):
            for layout in ("padding", "fragment", "register"):
                cfg = replace(
                    matched,
                    group_tile_m=tm,
                    group_tile_n=tn,
                    stage_k=stage,
                    waves_per_group_m=wm,
                    waves_per_group_n=wn,
                    k_unroll=2,
                    right_in_registers=layout == "register",
                    b_lds_layout="padding" if layout == "register" else layout,
                )
                configs[f"m{tm}n{tn}w{wm}x{wn}k{stage}_{layout}"] = cfg
    return configs


@torch.inference_mode()
def main(args):
    m = args.m
    bench = runpy.run_path(
        str(LESSON.parents[1] / "06-repacked-weights/compare_pr1374.py")
    )
    head = subprocess.check_output(
        ["git", "-C", str(args.flydsl_src), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != bench["PR_HEAD"]:
        raise ValueError("Use the pinned FlyDSL PR 1374 checkout")
    sys.path.insert(0, str(args.flydsl_src.resolve()))
    from kernels.gemm import rdna4_mxfp4 as pr

    perf = runpy.run_path(str(args.flydsl_src / "tests/perf/bench_rdna4_mxfp4.py"))
    lesson = runpy.run_path(str(args.lesson))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", 0)
    driver = None
    if args.profile:
        driver = ctypes.CDLL("librocprofiler-sdk-roctx.so")
        driver.roctxProfilerPause(0)
    rows = json.loads((HERE / "aiter8835-gfx1201/winners.json").read_text())
    record = next(r for r in rows if r["shape"] == [m, N, K])
    digests = record["identity"]["weights"]
    packed = checkpoint_tensor(
        args.weights, "gdn_ba", "weight", N, K // 2, device, digests
    )
    scales = checkpoint_tensor(
        args.weights, "gdn_ba", "weight_scale", N, K // 32, device, digests
    )
    folded = lesson["prepare_lane_weights"](packed, scales)
    upstream = pr.prepare_weights(packed, scales)
    x = torch.randn(
        (m, K),
        device=device,
        generator=torch.Generator(device=device).manual_seed(args.seed),
    ).to(torch.float8_e4m3fn)
    xs = torch.ones(m, device=device)
    out = torch.empty((m, N), dtype=torch.bfloat16, device=device)
    cols = torch.arange(N, device=device)
    expected = (x.float() @ bench["decode_rows"](packed, scales).T).bfloat16().float()
    flush = torch.ones(256 * 1024**2, dtype=torch.uint8, device=device)
    configs = candidates(lesson["Config"](**record["config"]))
    actual = lesson["default_config"](m, N, K, folded.folded, device)
    if args.lesson.resolve() == LESSON.resolve() and actual != configs["deployed"]:
        raise ValueError("The current dispatch differs from the archived baseline")
    if args.extra:
        configs.update(
            {
                k: lesson["Config"](**v)
                for k, v in json.loads(args.extra.read_text()).items()
            }
        )
    labels = args.labels or ["pr", *configs]
    report = {
        "shape": [m, N, K],
        "pr_head": head,
        "weights": digests,
        "seed": args.seed,
        "rounds": args.rounds,
        "device": os.environ.get("HIP_VISIBLE_DEVICES", "0"),
        "pr_config": pr.choose_config(
            m, N, K, upstream.mode, **pr.get_device_capabilities(0)
        ),
        "configs": {},
        "samples": {},
    }
    # Each named module gets its own JIT specializations and workspace cache.
    implementations = {}
    for name, config_name, source in args.kernel:
        implementations[name] = (runpy.run_path(source), config_name)
    launches = {}
    for label in labels:
        if label == "pr":
            launches[label] = partial(pr.gemm, x, upstream, xs, out=out)
        elif label == "selected":
            launches[label] = partial(lesson["matmul_mxfp4_lanes"], x, folded, out=out)
            report["configs"][label] = asdict(actual)
        elif label in ("pr_one_stage", "pr_no_lookahead", "pr_no_sched"):
            overrides = {
                "pr_one_stage": {"stages": 1},
                "pr_no_lookahead": {"operand_prefetch": 0},
                "pr_no_sched": {"schedule": "none"},
            }
            config = {**report["pr_config"], **overrides[label]}
            launches[label] = partial(pr.gemm, x, upstream, xs, out=out, config=config)
            report["configs"][label] = config
        else:
            module, config_name = implementations.get(label, (lesson, label))
            cfg = module["Config"](**asdict(configs[config_name]))
            module["validate_config"](cfg, (m, N, K))
            launches[label] = partial(
                module["matmul_mxfp4_lanes"], x, folded, config=cfg, out=out
            )
            report["configs"][label] = asdict(cfg)
    if args.dump_graphs:
        args.dump_graphs.mkdir(parents=True, exist_ok=True)
        stream = torch.cuda.Stream()
        dot = ctypes.CDLL("libamdhip64.so").hipGraphDebugDotPrint
        dot.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint)
        dot.restype = ctypes.c_int
        for label, launch in launches.items():
            launch()
            torch.cuda.synchronize()
            for calls in (1, 2):
                graph = torch.cuda.CUDAGraph(keep_graph=True)
                events = [
                    torch.cuda.Event(enable_timing=True, external=True)
                    for _ in range(2)
                ]
                with torch.cuda.graph(graph, stream=stream):
                    events[0].record()
                    for _ in range(calls):
                        launch()
                    events[1].record()
                path = args.dump_graphs / f"{label}-{calls}.dot"
                status = dot(graph.raw_cuda_graph(), os.fsencode(path), 0)
                if status:
                    raise RuntimeError(f"HIP graph dump failed with status {status}")
        return
    if driver:
        for launch in launches.values():
            out.fill_(float("nan"))
            perf["check"](launch(), expected)
        profile(driver, launches, flush, x, xs, "gdn", args.rounds, args.seed)
        return
    for start in range(0, len(labels), 8):
        batch = {k: launches[k] for k in labels[start : start + 8]}
        samples = bench["paired"](
            batch,
            dict.fromkeys(batch, expected),
            x,
            cols,
            out,
            flush,
            xs,
            perf,
            args.rounds,
            args.seed,
        )
        report["samples"].update(samples)
        atomic_json(args.output, report)
        print(
            [(k, round(bench["score"](v), 2)) for k, v in samples.items()], flush=True
        )
        lesson["_workspace_for"].cache_clear()
    if len(labels) <= 8:
        ref = pr.gemm(x, upstream, xs)
        report["full_rms"] = {
            k: bench["full_output_errors"](x, packed, scales, fn(), ref)
            for k, fn in launches.items()
        }
        atomic_json(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lesson", type=Path, default=LESSON)
    parser.add_argument(
        "--kernel",
        action="append",
        nargs=3,
        default=[],
        metavar=("LABEL", "CONFIG", "SOURCE"),
        help="Benchmark a named source variant with an existing lesson configuration.",
    )
    parser.add_argument(
        "--m", type=int, default=M, help="GDN B/A row count in winners.json"
    )
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--flydsl-src", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=113)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dump-graphs", type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if not args.profile and not args.dump_graphs and args.output is None:
        parser.error("timing requires --output")
    main(args)
