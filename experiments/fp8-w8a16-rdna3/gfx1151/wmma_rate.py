"""Measure the BF16 WMMA rate with register-resident operands on gfx1151."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

import bench
from workload import digest


@triton.jit
def repeat_dot(a, b, c, steps: tl.constexpr, height: tl.constexpr, width: tl.constexpr):
    wave = tl.program_id(0)
    row = tl.arange(0, height)[:, None]
    col = tl.arange(0, width)[None, :]
    k = tl.arange(0, 16)
    x = tl.load(a + (wave * height + row) * 16 + k[None, :])
    y = tl.load(b + (wave * width + col) * 16 + k[:, None])
    acc = tl.full((height, width), 0, tl.float32)
    for _ in tl.range(steps, loop_unroll_factor=2):
        acc = tl.dot(x, y, acc)
    tl.store(c + (wave * height + row) * width + col, acc)


def probe(h, w, waves, steps):
    a = torch.randint(-3, 4, (waves, h, 16), device="cuda").bfloat16()
    b = torch.randint(-3, 4, (waves, w, 16), device="cuda").bfloat16()
    c = torch.empty(waves, h, w, device="cuda", dtype=torch.float32)

    def launch():
        return repeat_dot[(waves,)](a, b, c, steps, h, w, num_warps=1, num_stages=1)

    compiled = launch()
    instructions = compiled.asm["amdgcn"].count("v_wmma_f32_16x16x16_bf16")
    assert instructions >= h * w // 256 and compiled.n_spills == 0
    # The exact outputs are integers. WMMA can introduce small rounding errors.
    expected = torch.bmm(a.float(), b.float().transpose(1, 2)) * steps
    error = (c - expected).abs().max().item()
    assert error < 0.5, error
    graph = bench.graph(launch)
    flops = 2 * waves * h * w * 16 * steps
    repeats = max(1, int(36e9 / flops))
    us = bench.measure({"dot": graph}, 13, repeats, 1, steps)["dot"]
    return {
        "height": h,
        "width": w,
        "waves": waves,
        "steps": steps,
        "static_wmma_instructions": instructions,
        "vgprs": compiled.n_regs,
        "max_abs_error": error,
        "repeats": repeats,
        "us": us,
        "tflops": flops / median(us) / 1e6,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    meta = bench.setup()
    torch.manual_seed(2181)
    samples = [
        probe(h, w, waves, steps)
        for h, w in ((16, 32), (32, 32), (32, 64), (64, 64))
        for waves in (1280, 2560)
        for steps in (512, 2048)
    ]
    data = {
        "device": meta,
        "triton": triton.__version__,
        "source": digest(Path(__file__)),
        "samples": samples,
    }
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Best median {max(x['tflops'] for x in samples):.3f} TFLOP/s")
