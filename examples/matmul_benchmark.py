"""Compare the BF16 teaching kernels with PyTorch; performance is never a test.

Run: pixi run matmul-bench --timing host
Host measurements include Python dispatch and batch synchronization overhead.
"""

import argparse
import importlib.util
import json
import statistics
import sys
import time
from functools import partial
from pathlib import Path

# Import FlyDSL before torch so the compiler's LLVM libraries are loaded first.
import flydsl  # noqa: F401
import torch

ROOT = Path(__file__).resolve().parents[1]
STAGES = (
    "00-naive",
    "01-coalesced-access",
    "02-register-tiling",
    "03-shared-memory",
    "04-vectorized-copy",
    "05-matrix-instructions",
    "06-lds-swizzle",
    "07-interleaved-loads",
    "07a-buffer-access",
    "07b-operand-staging",
    "07c-grouped-traversal",
    "08-parameter-tuning",
)
PRACTICE_4X4_STAGES = ("02-register-tiling", "03-shared-memory")


def measure(launch, timing, repeats):
    for _ in range(3):
        launch()
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        if timing == "gpu-event":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                launch()
            end.record()
            end.synchronize()
            milliseconds = start.elapsed_time(end) / repeats
        else:
            torch.cuda.synchronize()
            start_time = time.perf_counter()
            for _ in range(repeats):
                launch()
            torch.cuda.synchronize()
            milliseconds = (time.perf_counter() - start_time) * 1000 / repeats
        samples.append(milliseconds)
    median = statistics.median(samples)
    return median if median > 0 else None


def comparison(
    kernel_map,
    timing="auto",
    repeats=20,
    *,
    right_layout="row-major",
    shape=(1024, 1024, 1024),
):
    """Validate and time GPU launches on shared inputs and a preallocated output."""
    m, n, k = shape
    generator = torch.Generator().manual_seed(13)
    a_cpu = torch.randn(m, k, generator=generator).to(torch.bfloat16)
    b_cpu = torch.randn(k, n, generator=generator).to(torch.bfloat16)
    a, b = a_cpu.cuda(), b_cpu.cuda()
    if right_layout == "column-major":
        b = b.t().contiguous().t()
    elif right_layout != "row-major":
        raise ValueError(f"Unknown B layout: {right_layout}")
    expected_stride = (1, k) if right_layout == "column-major" else (n, 1)
    assert b.stride() == expected_stride
    c = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    expected = (a_cpu.float() @ b_cpu.float()).to(torch.bfloat16)
    launches = {
        name: partial(kernel, a, b, out=c)
        for name, kernel in kernel_map.items()
    }
    launches["torch.matmul"] = partial(torch.matmul, a, b, out=c)
    for launch in launches.values():
        c.fill_(float("nan"))
        launch()
        torch.cuda.synchronize()
        torch.testing.assert_close(c.cpu(), expected, rtol=0.016, atol=0.03125)
    method = "gpu-event" if timing == "auto" else timing
    times = {
        name: measure(launch, method, repeats) for name, launch in launches.items()
    }
    fallback = timing == "auto" and any(value is None for value in times.values())
    if fallback:
        # Retime EVERY implementation so a comparison never mixes clock methods.
        method = "host"
        times = {
            name: measure(launch, method, repeats) for name, launch in launches.items()
        }
    metadata = {
        "gpu": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": "0.4.1 (repository pin)",
        "requested_timing": timing,
        "timing": method,
        "fallback": "GPU event timing unavailable; all implementations retimed with host clock"
        if fallback
        else None,
        "scope": "warm repeated buffers; preallocated output; median of five batches",
        "warmups": 3,
        "cpu_reference_threads": torch.get_num_threads(),
        "repeats": repeats,
        "shape_MNK": [m, n, k],
        "right_layout": right_layout,
        "right_stride": list(b.stride()),
        "packing": "input packing excluded from timing",
        "timing_note": "host includes dispatch and synchronization"
        if method == "host"
        else "zero event durations are unavailable, not infinite throughput",
        "baseline": "GPU torch.matmul; underlying BLAS backend not identified",
    }
    rows = [
        {
            "kernel": name,
            "shape_MNK": [m, n, k],
            "right_layout": right_layout,
            "right_stride": list(b.stride()),
            "ms": milliseconds,
            "effective_TFLOP_s": 2 * m * n * k / (milliseconds * 1e9)
            if milliseconds is not None
            else None,
            "status": "ok"
            if milliseconds is not None
            else "GPU event timing unavailable",
        }
        for name, milliseconds in times.items()
    ]
    return metadata, rows


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timing", choices=("auto", "gpu-event", "host"), default="auto"
    )
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument(
        "--shape",
        type=int,
        nargs=3,
        metavar=("M", "N", "K"),
        help="override the default 1024 × 1024 × 1024 benchmark shape",
    )
    parser.add_argument(
        "--check-only", action="store_true", help="run correctness without timing"
    )
    parser.add_argument(
        "--stage", action="append", choices=STAGES, help="select a stage (repeatable)"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--practice",
        dest="source",
        action="store_const",
        const="practice.py",
        help="benchmark the selected practice scripts",
    )
    source.add_argument(
        "--practice-4x4",
        dest="source",
        action="store_const",
        const="practice-4x4.py",
        help="benchmark the alternate 4×4 practice scripts",
    )
    parser.set_defaults(source="solution.py")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.shape is not None and (min(args.shape) < 1 or args.check_only):
        parser.error("--shape requires positive dimensions and a benchmark run")
    available = PRACTICE_4X4_STAGES if args.source == "practice-4x4.py" else STAGES
    args.stage = args.stage or available
    if any(stage not in available for stage in args.stage):
        parser.error(
            "4×4 practice is available for 02-register-tiling and 03-shared-memory"
        )
    return args


def load_lesson(stage, source):
    path = ROOT / "lessons/01-gpu-programming/13-matmul" / stage / source
    name = f"_matmul_{stage.replace('-', '_')}_{path.stem.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import the matmul lesson at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[spec.name]
        raise
    finally:
        sys.path.pop(0)
    return module


def main():
    torch.set_num_threads(1)
    args = arguments()
    architecture = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if architecture not in ("gfx1151", "gfx1152", "gfx1201"):
        raise SystemExit(
            f"this course's WMMA benchmark supports gfx1151/gfx1152/gfx1201; detected {architecture}"
        )
    modules = {stage: load_lesson(stage, args.source) for stage in args.stage}
    try:
        if args.check_only:
            for stage, module in modules.items():
                print(stage, module.solve())
            return
        # Compare each kernel against PyTorch with the same physical B layout.
        groups = {}
        for stage, module in modules.items():
            layout = getattr(module, "RIGHT_LAYOUT", "row-major")
            groups.setdefault(layout, {})[stage] = module.matmul_bf16
        for layout, kernels in groups.items():
            metadata, rows = comparison(
                kernels,
                args.timing,
                args.repeats,
                right_layout=layout,
                shape=tuple(args.shape) if args.shape else (1024, 1024, 1024),
            )
            print(json.dumps(metadata))
            for row in rows:
                print(json.dumps(row), flush=True)
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None


if __name__ == "__main__":
    main()
