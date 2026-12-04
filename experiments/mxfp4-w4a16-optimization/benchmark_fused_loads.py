"""Time both B staging routes against the frozen channel-first raw-load kernel."""

import argparse
import hashlib
import json
import random
import runpy
import statistics
import sys
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch

QUANTIZED = (
    Path(__file__).resolve().parents[2]
    / "lessons/01-gpu-programming/14-quantized-matmul"
)
LESSON = QUANTIZED / "mxfp4/rdna3/w4a16"
SOURCES = {
    "raw": LESSON / "benchmark_fused_raw.py",
    "tiled": LESSON / "03-fused-dequant-matmul/solution.py",
}
TIMING = runpy.run_path(str(QUANTIZED / "benchmark.py"))
SEEDS = (6101, 6202, 6303)
BATCHES = 15
REPLAYS = 12


def compare(shape, seed, models):
    m, n, k = shape
    config = models["tiled"]["default_config"](shape)
    models["tiled"]["validate_config"](config, shape)
    generator = torch.Generator().manual_seed(seed)
    packed = torch.randint(256, (n, k // 2), generator=generator, dtype=torch.uint8)
    scales = torch.randint(
        125, 130, (n, k // 32), generator=generator, dtype=torch.uint8
    )
    a = (torch.randn((m, k), generator=generator) * k**-0.5).bfloat16()
    dense = models["raw"]["torch_dequantize_mxfp4"](packed, scales, (k, n))
    expected = (a.float() @ dense.float()).bfloat16().cuda()
    a, packed, scales = a.cuda(), packed.cuda(), scales.cuda()
    storage = torch.full((m * n + 16,), -99, device=a.device, dtype=a.dtype)
    out = storage[:-16].view(m, n)
    flip_weights = partial(packed.bitwise_xor_, 0x88)
    graph_gemms = 32 if n < 128 and k <= 256 else 6
    rng = random.Random(seed + n)
    routes = [False, True]
    rng.shuffle(routes)
    for direct in routes:
        settings = asdict(replace(config, right_in_registers=direct))
        graphs = {}
        names = list(models)
        rng.shuffle(names)
        for name in names:
            model = models[name]
            launch = partial(
                model["matmul_mxfp4_w4a16"],
                a,
                packed,
                scales,
                out=out,
                config=model["Config"](**settings),
            )
            graphs[name] = TIMING["capture"](
                launch, flip_weights, out, storage[-16:], expected, graph_gemms
            )
        for _ in range(12):
            for graph in graphs.values():
                graph.replay()
        torch.cuda.synchronize()
        _, times, orders = TIMING["measure"](
            graphs, graph_gemms, BATCHES, REPLAYS, seed
        )
        paired = statistics.median(
            t / r for t, r in zip(times["tiled"], times["raw"], strict=True)
        )
        route = "register" if direct else "lds"
        print(
            f"{shape} {route} seed {seed}  {100 * (paired - 1):+.2f}%",
            file=sys.stderr,
            flush=True,
        )
        yield {
            "mnk": shape,
            "route": route,
            "config": settings,
            "seed": seed,
            "gemms_per_graph": graph_gemms,
            "batch_orders": orders,
            "capture_order": names,
            "us_per_matmul": {
                name: [ms * 1000 for ms in values] for name, values in times.items()
            },
            "median_paired_delta_percent": 100 * (paired - 1),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape", type=int, nargs=3, action="append", metavar=("M", "N", "K")
    )
    args = parser.parse_args()
    torch.set_num_threads(8)
    models = {name: runpy.run_path(str(path)) for name, path in SOURCES.items()}
    shapes = args.shape or models["tiled"]["SHAPES"]
    samples = []
    for seed in SEEDS:
        order = [tuple(shape) for shape in shapes]
        random.Random(seed).shuffle(order)
        for shape in order:
            samples.extend(compare(shape, seed, models))
    device = torch.cuda.get_device_properties(0)
    report = {
        "device": device.name,
        "arch": device.gcnArchName,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": version("flydsl"),
        "source_sha256": {
            name: hashlib.sha256(p.read_bytes()).hexdigest()
            for name, p in SOURCES.items()
        },
        "seeds": SEEDS,
        "batches": BATCHES,
        "graph_replays_per_batch": REPLAYS,
        "samples": samples,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
