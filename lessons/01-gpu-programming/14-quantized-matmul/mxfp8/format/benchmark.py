"""Compare standalone MXFP8 decoders from the same byte and scale tensors."""

import argparse
import hashlib
import json
import runpy
from functools import partial
from importlib.metadata import version
from math import ceil
from pathlib import Path

import flydsl.expr as fx
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "02-vector-dequant/solution.py"
LESSON = runpy.run_path(str(SOURCE))
BENCHMARK = runpy.run_path(str(HERE.parents[1] / "benchmark.py"))
CASES = (
    (32, 8192, 1),
    (31, 8193, 1),
    (512, 512, 1),
    (512, 512, 0),
    (8192, 1024, 0),
    (8193, 1025, 0),
    (4097, 7, 0),
)
DECODES_PER_GRAPH = 16


def compare(rows, columns, scale_axis):
    generator = torch.Generator().manual_seed(581)
    values = torch.randint(
        0, 255, (rows, columns), generator=generator, dtype=torch.uint8
    )
    values.masked_fill_(values == 0x7F, 0x7E)
    scale_shape = [rows, columns]
    scale_shape[scale_axis] = ceil(scale_shape[scale_axis] / LESSON["MX_BLOCK_K"])
    scales = torch.randint(
        110, 127, scale_shape, generator=generator, dtype=torch.uint8
    )
    expected = LESSON["_reference"](values, scales, scale_axis).cuda()
    values, scales = values.cuda(), scales.cuda()
    storage = torch.full(
        (rows * columns + 16,), -99, dtype=torch.bfloat16, device="cuda"
    )
    out = storage[:-16].view(rows, columns)

    selected = LESSON["_copy_geometry"](rows, columns, scale_axis)
    geometries = {"scalar": (1, 1, selected[2]), "selected": selected}
    if scale_axis == 0 and selected[1] > 1:
        geometries["one_row_per_lane"] = (1, *selected[1:])

    def launch(rows_per_lane, width, threads):
        LESSON["_launch_dequantize_mxfp8"](
            values,
            scales,
            out,
            rows,
            columns,
            scale_axis,
            rows_per_lane,
            width,
            threads,
            fx.Stream(torch.cuda.current_stream()),
        )

    flip_codes = partial(values.bitwise_xor_, 128)
    scale_check = (partial(scales.add_, 1), partial(scales.sub_, 1), expected * 2)
    callbacks = {
        name: partial(launch, *geometry) for name, geometry in geometries.items()
    }
    callbacks["selected"] = partial(
        LESSON["dequantize_mxfp8"], values, scales, scale_axis=scale_axis, out=out
    )
    events = {name: BENCHMARK["graph_timing_events"]() for name in geometries}
    graphs = {
        name: BENCHMARK["capture"](
            callback,
            flip_codes,
            out,
            storage[-16:],
            expected,
            DECODES_PER_GRAPH,
            events=events[name],
            input_checks=(scale_check,),
        )
        for name, callback in callbacks.items()
    }
    medians, samples, orders = BENCHMARK["measure"](
        graphs, DECODES_PER_GRAPH, 7, 5, 581, events=events
    )
    return {
        "shape": [rows, columns],
        "scale_axis": scale_axis,
        "geometry": {
            name: dict(
                zip(
                    ("rows_per_lane", "values_per_lane", "threads"),
                    geometry,
                    strict=True,
                )
            )
            for name, geometry in geometries.items()
        },
        "median_ms": medians,
        "samples_ms": samples,
        "batch_orders": orders,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        type=int,
        nargs=3,
        metavar=("ROWS", "COLUMNS", "SCALE_AXIS"),
        action="append",
    )
    args = parser.parse_args()
    cases = args.case or CASES
    if any(
        min(rows, columns) <= 0 or axis not in (0, 1) for rows, columns, axis in cases
    ):
        parser.error("Provide positive dimensions and a scale axis of 0 or 1")
    torch.set_num_threads(1)
    report = {
        "device": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "timing": "GPU events inside each graph, per decode from original bytes and scales to BF16",
        "decodes_per_graph": DECODES_PER_GRAPH,
        "decoder_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "cases": [compare(*case) for case in cases],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
