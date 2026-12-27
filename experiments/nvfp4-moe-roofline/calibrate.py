"""Sustained streaming-read and dense BF16 reference rates on the test device."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nvfp4-moe-prepared"))

from common import capture, digest, measure, metadata


@triton.jit
def stream_read(x, out, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    v = tl.load(x + block * BLOCK + tl.arange(0, BLOCK))
    tl.store(out + block, tl.sum(v, 0))


def time(fn):
    g = capture(fn)
    return measure({"probe": (g,)}, 13, warm=True)["probe"]


def bandwidth():
    for mib in (128, 256):
        n = mib * 2**18
        x = torch.randn(n, device="cuda")
        for block in (1024, 2048, 4096, 8192):
            out = x.new_empty(n // block)
            for warps in (4, 8):
                us = time(
                    lambda block=block, warps=warps, x=x, out=out: stream_read[
                        (len(out),)
                    ](x, out, block, num_warps=warps)
                )
                torch.testing.assert_close(
                    out[:32], x.view(-1, block)[:32].sum(-1), atol=1e-4, rtol=1e-4
                )
                yield {
                    "mib": mib,
                    "block": block,
                    "warps": warps,
                    "us": us,
                    "gbps": n * 4 / median(us) / 1000,
                }


def compute():
    for n in (2048, 4096, 8192):
        a = torch.randn((n, n), device="cuda", dtype=torch.bfloat16)
        b = torch.randn_like(a)
        out = torch.empty_like(a)
        for transpose in (False, True):
            y = b.T if transpose else b
            us = time(lambda a=a, y=y, out=out: torch.mm(a, y, out=out))
            assert torch.isfinite(out).all()
            yield {
                "n": n,
                "transpose": transpose,
                "us": us,
                "tflops": 2 * n**3 / median(us) / 1e6,
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(128)
    doc = {
        "device": metadata(),
        "source": digest(Path(__file__)),
        "triton": triton.__version__,
        "read": list(bandwidth()),
        "compute": list(compute()),
    }
    args.output.write_text(json.dumps(doc, indent=1) + "\n")
    for kind, unit in (("read", "gbps"), ("compute", "tflops")):
        print(kind, [round(row[unit], 2) for row in doc[kind]])
