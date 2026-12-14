"""Compare lesson 04 dispatch with load-time NVFP4 weight preparation on gfx1151."""

import argparse
import atexit
import ctypes
import json
import runpy
import statistics
import subprocess
import tempfile
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
QUANT = ROOT / "lessons/01-gpu-programming/14-quantized-matmul"
NV = QUANT / "nvfp4/rdna3/w4a16"
FLAT_REVISION = "e5adf0c091e880ca0498d5f4bb7d933fc378d07a"
tuned = runpy.run_path(str(NV / "04-tune-matmul/solution.py"))
graph = runpy.run_path(str(QUANT / "benchmark.py"))
fmt = runpy.run_path(str(QUANT / "nvfp4/rdna3/format/benchmark.py"))
decoder = runpy.run_path(str(fmt["TUNED"]))


def repack(packed, scales):
    """Pair adjacent output channels in each byte of a K-major matrix."""
    even, odd = packed.T[:, 0::2], packed.T[:, 1::2]
    low_k = (even & 15) | (odd << 4)
    high_k = (even >> 4) | (odd & 240)
    return torch.stack((low_k, high_k), dim=1).flatten(), scales.T.contiguous()


def prep_time(fn):
    fn()
    samples = []
    for _ in range(9):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        result = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        del result
    return statistics.median(samples)


def historical_repacked():
    """Load the channel-pair and fixed-scale APIs used by the original sweeps."""
    revision = "3bdc680a9e220c2000a41819f5cd4b2a855d0d4e"
    lesson = NV / "06-repacked-weights/solution.py"
    source = subprocess.check_output(
        ["git", "show", f"{revision}:{lesson.relative_to(ROOT)}"], cwd=ROOT
    )
    # FlyDSL may inspect the file when it compiles a new shape.
    directory = tempfile.TemporaryDirectory()
    atexit.register(directory.cleanup)
    path = Path(directory.name) / "solution.py"
    path.write_bytes(source)
    return runpy.run_path(str(path))


def historical_kernels(directory):
    lesson = NV / "03-fused-dequant-matmul/solution.py"
    source = subprocess.check_output(
        ["git", "show", f"{FLAT_REVISION}:{lesson.relative_to(ROOT)}"], cwd=ROOT
    )
    modules = {}
    for name in ("flat", "padded"):
        folder = Path(directory) / name
        folder.mkdir()
        path = folder / "solution.py"
        path.write_bytes(source)
        if name == "padded":
            patch = Path(__file__).resolve().with_name("padding.patch")
            subprocess.run(
                ["git", "apply", "--no-index", str(patch)], cwd=folder, check=True
            )
        modules[name] = runpy.run_path(str(path))
    return modules


def profiler_control(roctx, enabled):
    fn = roctx.roctxProfilerResume if enabled else roctx.roctxProfilerPause
    if fn(ctypes.c_uint64(0)):
        raise RuntimeError("ROCTx profiler control failed")


def run(args, kernels):
    flat_kernel, padded = kernels["flat"], kernels["padded"]
    roctx = None
    if args.profile:
        roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so")
        profiler_control(roctx, False)
    torch.manual_seed(args.seed)
    report = {
        "gpu": torch.cuda.get_device_properties(0).gcnArchName,
        "seed": args.seed,
        "projections": {},
    }
    for proj in ("down", "gate"):
        prefix = f"model.language_model.layers.0.mlp.{proj}_proj"
        packed, scales, divisor = fmt["checkpoint_inputs"](args.checkpoint, prefix)
        n, half_k = packed.shape
        k = half_k * 2
        flat, flat_scales = repack(packed, scales)
        reference = fmt["reference"](decoder, packed, scales, divisor, k, True)
        dense = torch.empty_like(reference)
        decode = partial(
            decoder["dequantize_scale_group"],
            packed,
            scales,
            divisor,
            k,
            out=dense,
            scale_is_divisor=True,
        )
        decode()
        assert torch.equal(reference, dense)
        results = {"cases": {}}
        report["projections"][proj] = results
        if not roctx:
            results["preparation_ms"] = {
                "flat": prep_time(partial(repack, packed, scales)),
                "dense": prep_time(decode),
            }
        for m in args.rows:
            config = tuned["select_config"]((m, n, k))
            a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            expected = torch.mm(a, reference.T)
            storage = torch.full((m * n + 16,), -99, device="cuda", dtype=a.dtype)
            out, guard = storage[:-16].view(m, n), storage[-16:]
            native = partial(
                tuned["matmul_nvfp4_tiled"],
                a,
                packed,
                scales,
                divisor,
                scale_is_divisor=True,
                out=out,
                workspace=dense,
            )
            launches = {"native": (native, partial(packed.bitwise_xor_, 0x88))}
            if config:
                launch = partial(
                    flat_kernel["matmul_nvfp4_w4a16"],
                    a,
                    flat,
                    flat_scales,
                    divisor,
                    config=flat_kernel["Config"](**asdict(config)),
                    scale_is_divisor=True,
                    out=out,
                )
                launches["flat"] = (launch, partial(flat.bitwise_xor_, 0x88))
                padded_native = partial(
                    padded["matmul_nvfp4_w4a16"],
                    a,
                    packed,
                    scales,
                    divisor,
                    config=padded["Config"](**asdict(config)),
                    scale_is_divisor=True,
                    out=out,
                )
                launches["padded"] = (padded_native, partial(packed.bitwise_xor_, 0x88))
            else:
                gemm = partial(torch.mm, a, dense.T, out=out)
                if roctx:
                    launches = {"decode": (decode, None), "gemm": (gemm, None)}
                else:
                    launches["dense"] = (gemm, dense.neg_)
            if roctx:
                for name, (launch, _) in launches.items():
                    launch()
                    torch.cuda.synchronize()
                    profiler_control(roctx, True)
                    try:
                        for r in range(3):
                            roctx.roctxRangePushA(f"{proj}_m{m}_{name}_r{r}".encode())
                            try:
                                launch()
                                torch.cuda.synchronize()
                            finally:
                                roctx.roctxRangePop()
                    finally:
                        profiler_control(roctx, False)
            else:
                graphs, events = {}, {}
                for name, (launch, flip) in launches.items():
                    events[name] = graph["graph_timing_events"]()
                    graphs[name] = graph["capture"](
                        launch, flip, out, guard, expected, 1, events=events[name]
                    )
                medians, samples, _ = graph["measure"](
                    graphs, 1, 7, 3, m + args.seed - 20261203, events=events
                )
                results["cases"][m] = {"median_ms": medians, "samples_ms": samples}
                print(proj, m, medians, flush=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("timings.json"))
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--rows", nargs="+", type=int, default=[1, 16, 32, 64, 128, 256, 512, 1024]
    )
    with torch.inference_mode(), tempfile.TemporaryDirectory() as tmp:
        run(parser.parse_args(), historical_kernels(tmp))
