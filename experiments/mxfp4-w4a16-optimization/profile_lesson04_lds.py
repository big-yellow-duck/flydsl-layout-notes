"""Profile LDS bank conflicts on the shapes and schedules from MXFP4 lesson 04."""

import argparse
import ctypes
import hashlib
import json
import runpy
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_large_tiles import DECODER, PROJECTIONS_TO_TEST
from benchmark_qwen38_vllm import LESSON, PROJECTIONS, activation, inputs, reference_for

HERE = Path(__file__).resolve().parent
SWEEP = HERE / "results/large-tiles-gfx1151.json"
TUNING = LESSON.parents[1] / "04-tune-matmul/solution.py"


def profiler_control(roctx, enabled):
    function = roctx.roctxProfilerResume if enabled else roctx.roctxProfilerPause
    if function(ctypes.c_uint64(0)):
        raise RuntimeError("ROCTx profiler control failed")


def profile(roctx, name, launch, rounds):
    torch.cuda.synchronize()
    profiler_control(roctx, True)
    try:
        for i in range(rounds):
            roctx.roctxRangePushA(f"{name}_r{i + 1}".encode())
            try:
                launch()
                torch.cuda.synchronize()
            finally:
                roctx.roctxRangePop()
    finally:
        profiler_control(roctx, False)


def measure_case(
    roctx, args, fused, tuning, decode, case, packed, scales, w, expected_for
):
    shape = tuple(case["shape"])
    m, _, k = shape
    prefix = f"{case['projection']}_m{m}"
    a = activation(m, k, 9131).cuda()
    expected = expected_for(a)
    out = torch.empty_like(expected)
    options = {name: fused["Config"](**cfg) for name, cfg in case["configs"].items()}
    # select_config comes from a different module import of the Config class.
    config = tuning(shape)
    selected = "two_launch"
    if config is not None:
        config = fused["Config"](**asdict(config))
        selected = next(
            (name for name, cfg in options.items() if cfg == config), "lesson04"
        )
        options[selected] = config
    best = min(case["configs"], key=case["median_ms"].get)
    profiles = args.config or (*options, "two_launch")
    aliases = {"selected": selected, "best_fused": best}
    profiles = {aliases.get(name, name) for name in profiles}

    def check():
        torch.testing.assert_close(out, expected, rtol=0.016, atol=0.03125)

    recorded = {}
    for name, cfg in options.items():
        if name not in profiles:
            continue
        print(f"{prefix}_{name}", flush=True)
        launch = partial(
            fused["matmul_mxfp4_w4a16"], a, packed, scales, out=out, config=cfg
        )
        launch()
        check()
        profile(roctx, f"{prefix}_{name}", launch, args.rounds)
        recorded[name] = cfg
        fused["_workspace_for"].cache_clear()

    if "two_launch" in profiles:
        print(f"{prefix}_two_launch", flush=True)
        dequant = partial(decode, packed, scales, k, out=w)
        gemm = partial(torch.mm, a, w.T, out=out)
        dequant()
        gemm()
        check()
        profile(roctx, f"{prefix}_dequant", dequant, args.rounds)
        profile(roctx, f"{prefix}_bf16_gemm", gemm, args.rounds)
    return {
        "projection": case["projection"],
        "shape": shape,
        "lesson04_selected": selected,
        "fastest_fused_in_timing_sweep": best,
        "configs": {name: asdict(cfg) for name, cfg in recorded.items()},
        "lds_bytes": {name: cfg.lds_bytes for name, cfg in recorded.items()},
        "profiled_two_launch": "two_launch" in profiles,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--projection", choices=PROJECTIONS_TO_TEST, action="append")
    parser.add_argument("--m", type=int, nargs="+")
    parser.add_argument(
        "--config",
        action="append",
        help="Profile a sweep config name, selected, best_fused, or two_launch",
    )
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")

    torch.set_num_threads(4)
    roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    profiler_control(roctx, False)
    roctx.roctxRangePushA.argtypes = (ctypes.c_char_p,)
    device = torch.cuda.get_device_properties(0)
    sweep = json.loads(SWEEP.read_bytes())
    checkpoint = json.loads((args.weights / "manifest.json").read_bytes())
    if checkpoint["revision"] != sweep["revision"]:
        raise ValueError("Weight dump revision differs from the lesson 04 timing sweep")
    fused = runpy.run_path(str(LESSON))
    tuning = runpy.run_path(str(TUNING))["select_config"]
    decode = runpy.run_path(str(DECODER))["dequantize_mxfp4"]
    root = HERE.parents[1]
    sources = (Path(__file__).resolve(), LESSON, TUNING, DECODER, SWEEP)
    result = {
        "gpu": device.name,
        "arch": device.gcnArchName,
        "flydsl": version("flydsl"),
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "revision": checkpoint["revision"],
        "rounds": args.rounds,
        "source_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources
        },
        "cases": [],
    }
    for projection in args.projection or PROJECTIONS_TO_TEST:
        n, k = PROJECTIONS[projection]
        packed, scales, dense = inputs(args.weights, projection, n, k)
        expected_for = reference_for(dense.float())
        del dense
        w = torch.empty((n, k), dtype=torch.bfloat16, device=packed.device)
        for case in sweep["cases"]:
            if case["projection"] != projection or (
                args.m and case["shape"][0] not in args.m
            ):
                continue
            row = measure_case(
                roctx,
                args,
                fused,
                tuning,
                decode,
                case,
                packed,
                scales,
                w,
                expected_for,
            )
            result["cases"].append(row)
            print(projection, row["shape"], row["lesson04_selected"], flush=True)
            args.metadata.write_text(json.dumps(result, indent=2) + "\n")
    if not result["cases"]:
        parser.error("No shapes from the timing sweep matched")


if __name__ == "__main__":
    main()
