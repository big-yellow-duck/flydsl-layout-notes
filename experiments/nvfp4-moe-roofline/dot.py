"""Calibrate the two-element BF16 dot used by the small-batch path."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nvfp4-moe-prepared"))

from common import MOE, capture, digest, measure, metadata


def _dot_bf16_pair(left, right, acc):
    pair_type = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair_type, fx.Uint32(left).ir_value())
    right = llvm.bitcast(pair_type, fx.Uint32(right).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


@flyc.kernel
def dots(
    x: fx.Tensor, y: fx.Tensor, z: fx.Tensor, ACC: fx.Constexpr, ITERS: fx.Constexpr
):
    lane = fx.block_idx.x * 128 + fx.thread_idx.x
    a = fx.make_rmem_tensor(ACC, fx.Uint32)
    acc = fx.make_rmem_tensor(ACC, fx.Float32)
    for j in fx.range_constexpr(ACC):
        a[j] = x[j, lane].to(fx.Uint32)
    b = y[lane].to(fx.Uint32)
    acc.fill(0)
    for _ in range(ITERS):
        for j in fx.range_constexpr(ACC):
            acc[j] = _dot_bf16_pair(a[j], b, acc[j])
    for j in fx.range_constexpr(ACC):
        z[j, lane] = acc[j]


@flyc.jit
def launch(
    x, y, z, N: fx.Constexpr, ACC: fx.Constexpr, ITERS: fx.Constexpr, stream: fx.Stream
):
    dots(x, y, z, ACC, ITERS).launch(
        grid=(N // 128, 1, 1), block=(128, 1, 1), stream=stream
    )


def run(n, acc, iters):
    x = torch.full((acc, n), 0x3F803F80, dtype=torch.int32, device="cuda")
    y = x[0].clone()
    out = torch.empty_like(x, dtype=torch.float32)
    graph = capture(
        lambda: launch(x, y, out, n, acc, iters, fx.Stream(torch.cuda.current_stream()))
    )
    out.zero_()
    graph.replay()
    assert (out == 2 * iters).all()
    us = measure({"dot": (graph,)}, 13, warm=True)["dot"]
    return {
        "lanes": n,
        "acc": acc,
        "iters": iters,
        "us": us,
        "tflops": 4 * n * acc * iters / median(us) / 1e6,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert (
        Path(__file__)
        .read_text()
        .split("def _dot_bf16_pair")[1]
        .split("@flyc.kernel")[0]
        .strip()
        == MOE.read_text()
        .split("def _dot_bf16_pair")[1]
        .split("def _dot_loads")[0]
        .strip()
    )
    data = [run(131072, a, it) for a in (2, 4, 8, 16, 32) for it in (256, 1024)]
    args.output.write_text(
        json.dumps(
            {"device": metadata(), "source": digest(Path(__file__)), "dot": data},
            indent=1,
        )
        + "\n"
    )
    print([round(case["tflops"], 2) for case in data])
