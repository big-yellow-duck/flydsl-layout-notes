"""Time read-only traffic with one FP32 checksum per block."""

import argparse
import json
import statistics
from importlib.metadata import version
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def read(x, y, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    values = tl.load(x + pid * BLOCK + tl.arange(0, BLOCK))
    tl.store(y + pid, tl.sum(values, axis=0))


def measure(mib, block):
    x = torch.rand(mib * 2**18, device="cuda")
    grid = (x.numel() // block,)
    y = torch.empty(grid, device="cuda")
    read[grid](x, y, block, num_warps=4)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        for _ in range(5):
            read[grid](x, y, block, num_warps=4)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    us = []
    for i in range(18):
        start.record()
        g.replay()
        end.record()
        end.synchronize()
        if i >= 5:
            us.append(start.elapsed_time(end) * 200)
    torch.testing.assert_close(x.sum(), y.sum())
    return {
        "mib": mib,
        "block": block,
        "us": us,
        "gbps": mib * 2**20 / 1e3 / statistics.median(us),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        results = [
            measure(mib, block) for mib in (256, 512) for block in (2048, 4096, 8192)
        ]
    props = torch.cuda.get_device_properties(0)
    data = {
        "gpu": props.name,
        "arch": props.gcnArchName,
        "cu": props.multi_processor_count,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": version("flydsl"),
        "triton": triton.__version__,
        "samples": results,
    }
    args.file.write_text(json.dumps(data))
    print(props.name, [round(r["gbps"], 1) for r in results])


if __name__ == "__main__":
    main()
