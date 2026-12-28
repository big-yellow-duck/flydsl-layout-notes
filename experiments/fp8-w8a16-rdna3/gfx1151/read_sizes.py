"""Check the streaming bandwidth at each distinct FP8 matrix size."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median

from workload import BW, CASES, HERE, RESULTS, digest

CALIBRATOR = HERE.parents[1] / "nvfp4-moe-roofline/calibrate.py"
SIZES = sorted({c["n"] * c["k"] for c in CASES.values()})


def probe(size, stream_read):
    import torch

    import bench

    count = max(2, math.ceil(96 * 2**20 / size))
    data = [torch.randn(size // 4, device="cuda") for _ in range(count)]
    graphs = {}
    outputs = []
    for block in (1024, 2048, 4096, 8192):
        if size % (block * 4):
            continue
        # Keep every output alive for the lifetime of its captured graphs.
        targets = [v.new_empty(size // (4 * block)) for v in data]
        outputs.extend(targets)
        for warps in (2, 4, 8):

            def launch(targets=targets, block=block, warps=warps):
                for v, out in zip(data, targets, strict=True):
                    stream_read[(len(out),)](v, out, block, num_warps=warps)

            graphs[f"{block}x{warps}"] = bench.graph(launch)
            torch.testing.assert_close(
                targets[0][:32],
                data[0].view(-1, block)[:32].sum(-1),
                atol=1e-4,
                rtol=1e-4,
            )
    assert graphs
    return {
        "bytes": size,
        "rotations": count,
        "samples_us": bench.measure(graphs, 17, 3, count, 2147),
    }


def collect():
    import torch
    import triton

    import bench

    cal = bench.load(CALIBRATOR, "calibrate")
    device = bench.setup()
    torch.manual_seed(5341)
    return {
        "device": device,
        "triton": triton.__version__,
        "rows": [probe(size, cal.stream_read) for size in SIZES],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--output", type=Path, default=RESULTS / "read_sizes.json.gz")
    args = parser.parse_args()
    sources = {
        "probe": digest(Path(__file__)),
        "harness": digest(HERE / "bench.py"),
        "calibrator": digest(CALIBRATOR),
    }
    if args.collect:
        data = collect()
        data["sources"] = sources
        args.output.write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))
    data = json.loads(gzip.decompress(args.output.read_bytes()))
    assert data["sources"] == sources
    assert data["device"]["arch"].split(":")[0] == "gfx1151"
    assert [row["bytes"] for row in data["rows"]] == SIZES
    print("Matrix bytes | Best GB/s | % of calibration | Projections")
    for r in data["rows"]:
        size = r["bytes"]
        assert size * r["rotations"] >= 96 * 2**20
        samples = r["samples_us"].values()
        assert all(len(v) == 17 and min(v) > 0 for v in samples)
        rate = size / min(map(median, samples)) / 1000
        names = [k for k, c in CASES.items() if size == c["n"] * c["k"]]
        print(f"{size:12} | {rate:9.2f} | {100 * rate / BW:16.1f} | {', '.join(names)}")
