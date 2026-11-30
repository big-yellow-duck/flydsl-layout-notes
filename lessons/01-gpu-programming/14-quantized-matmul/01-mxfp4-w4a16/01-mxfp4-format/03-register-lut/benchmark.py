"""Compare arithmetic and LUT decode with identical four-byte lane ownership."""

import argparse
import importlib.util
import json
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SHAPES = ((2, 257), (256, 2880), (5760, 2880))
GRAPH_LAUNCHES = 16
BATCHES = 9
REPLAYS = 8


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _measure_shape(decoder, timing, n, k):
    rng = torch.Generator().manual_seed(42)
    packed = torch.randint(256, (n, (k + 1) // 2), dtype=torch.uint8, generator=rng)
    scales = torch.randint(
        121, 133, (n, (k + 31) // 32), dtype=torch.uint8, generator=rng
    )
    expected = decoder._reference_weights(packed, scales, k).cuda()
    packed, scales = packed.cuda(), scales.cuda()
    storage = torch.full((n * k + 16,), -99, dtype=torch.bfloat16, device="cuda")
    out = storage[:-16].view(n, k)
    flip = partial(packed.bitwise_xor_, 0x88)

    graphs = {}
    for label, use_lut in (("arithmetic", False), ("lut", True)):
        decode = partial(
            decoder.dequantize_lut, packed, scales, k, out=out, use_lut=use_lut
        )
        decode()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        graphs[label] = timing.capture(
            decode, flip, out, storage[-16:], expected, GRAPH_LAUNCHES
        )

    medians, samples, orders = timing.measure(
        graphs, GRAPH_LAUNCHES, BATCHES, REPLAYS, 13
    )
    if any(time <= 0 for time in medians.values()):
        raise RuntimeError("GPU events did not report positive durations")
    return {
        "shape_NK": [n, k],
        "median_us": {name: ms * 1000 for name, ms in medians.items()},
        "arithmetic_over_lut": medians["arithmetic"] / medians["lut"],
        "samples_us": {
            name: [ms * 1000 for ms in values] for name, values in samples.items()
        },
        "batch_orders": orders,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape", type=int, nargs=2, metavar=("N", "K"), action="append"
    )
    args = parser.parse_args()
    shapes = args.shape or SHAPES
    if any(min(shape) <= 0 for shape in shapes):
        parser.error("N and K must be positive")

    torch.set_num_threads(1)
    decoder = _load_module("mxfp4_lut_2d", HERE / "solution.py")
    timing = _load_module("quantized_matmul_timing", HERE.parents[2] / "benchmark.py")
    device = torch.cuda.get_device_properties(0)
    report = {
        "device": device.name,
        "arch": device.gcnArchName,
        "flydsl": version("flydsl"),
        "hip": torch.version.hip,
        "torch": torch.__version__,
        "timing": "GPU event time per launch from warmed graph replays, preallocated output",
        "launches_per_graph": GRAPH_LAUNCHES,
        "batches": BATCHES,
        "replays_per_batch": REPLAYS,
        "shapes": [_measure_shape(decoder, timing, *shape) for shape in shapes],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
