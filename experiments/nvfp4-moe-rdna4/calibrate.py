"""Independent read, dot4, dense FP8 and K16 WMMA controls on the same GPU."""

import argparse
import json
import runpy
from pathlib import Path
from statistics import median

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import triton
import triton.language as tl
from common import LESSONS, RESULTS, capture, device, digest, measure
from flydsl._mlir.dialects import llvm

PROBE = LESSONS / "14-quantized-matmul/nvfp4/rdna4/w4a8/03-compute-roofline/solution.py"


@triton.jit
def _stream_read(x, out, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    v = tl.load(x + block * BLOCK + tl.arange(0, BLOCK))
    tl.store(out + block, tl.sum(v, 0))


def times(fn):
    graph = capture(fn)
    return measure({"probe": graph}, 21, target_us=5000, warmup_us=50000)["probe"]


def bandwidth():
    for mib in (128, 256, 512):
        n = mib * 2**18
        x = torch.randn(n, device="cuda")
        for block in (1024, 2048, 4096, 8192):
            out = x.new_empty(n // block)
            for warps in (4, 8):
                us = times(
                    lambda block=block, warps=warps, x=x, out=out: _stream_read[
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


def _dot4(left, right, acc):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.dot4.f32.fp8.fp8",
            [left.ir_value(), right.ir_value(), acc.ir_value()],
            [],
            [],
        )
    )


@flyc.kernel
def _dots(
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
            acc[j] = _dot4(a[j], b, acc[j])
    for j in fx.range_constexpr(ACC):
        z[j, lane] = acc[j]


@flyc.jit
def _launch(
    x, y, z, N: fx.Constexpr, ACC: fx.Constexpr, ITERS: fx.Constexpr, stream: fx.Stream
):
    _dots(x, y, z, ACC, ITERS).launch(
        grid=(N // 128, 1, 1), block=(128, 1, 1), stream=stream
    )


def dot(n, acc, iters):
    x = torch.full((acc, n), 0x38383838, dtype=torch.int32, device="cuda")
    y = x[0].clone()
    out = torch.empty_like(x, dtype=torch.float32)
    us = times(
        lambda: _launch(
            x, y, out, n, acc, iters, fx.Stream(torch.cuda.current_stream())
        )
    )
    assert (out == 4 * iters).all()
    return {
        "lanes": n,
        "acc": acc,
        "iters": iters,
        "us": us,
        "tflops": 8 * n * acc * iters / median(us) / 1e6,
    }


def compute():
    launch = runpy.run_path(str(PROBE))["_launch_probe_k16"]
    waves, steps = 8192, 512
    a = torch.ones((64, 16), device="cuda").to(torch.float8_e4m3fn)
    out = torch.empty((waves, 64, 16), device="cuda", dtype=torch.float32)
    seeds = torch.tensor(
        [[0x22222222, 0x38383838, 0x38383838, 0x38]] * 32,
        dtype=torch.int32,
        device="cuda",
    )
    for mode in ("wmma", "decode", "scale", "both"):
        decode, scale = mode in ("decode", "both"), mode in ("scale", "both")
        us = times(
            lambda decode=decode, scale=scale: launch(
                a,
                seeds,
                out,
                waves,
                steps,
                decode,
                scale,
                fx.Stream(torch.cuda.current_stream()),
            )
        )
        assert (out == (52 if scale else 40) * (steps // 2)).all()
        yield {
            "mode": mode,
            "waves": waves,
            "steps": steps,
            "us": us,
            "tflops": waves * steps * 64 * 16 * 16 * 2 / median(us) / 1e6,
        }


@triton.jit
def _dense(
    a, b, c, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid = tl.program_id(0)
    rows = (pid // (N // BN)) * BM + tl.arange(0, BM)
    cols = (pid % (N // BN)) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for k in range(0, N, BK):
        groups = k + tl.arange(0, BK)
        x = tl.load(a + rows[:, None] * N + groups[None, :])
        y = tl.load(b + cols[None, :] * N + groups[:, None])
        acc = tl.dot(x, y, acc)
    tl.store(c + rows[:, None] * N + cols[None, :], acc)


def dense():
    for n in (2048, 4096, 8192):
        a = torch.randint(-2, 3, (n, n), device="cuda").to(torch.float8_e4m3fn)
        b = torch.randint(-2, 3, (n, n), device="cuda").to(torch.float8_e4m3fn)
        c = torch.empty((n, n), dtype=torch.bfloat16, device="cuda")
        for bm, bn, bk, warps in [
            (128, 128, 64, 4),
            (128, 128, 64, 8),
            (64, 128, 64, 4),
            (128, 64, 64, 4),
            (128, 128, 32, 4),
            (64, 64, 64, 4),
        ]:

            def matmul(a=a, b=b, c=c, n=n, bm=bm, bn=bn, bk=bk, warps=warps):
                _dense[(n * n // (bm * bn),)](a, b, c, n, bm, bn, bk, num_warps=warps)

            us = times(matmul)
            torch.testing.assert_close(
                c[:32, :32],
                (a[:32].float() @ b[:32].float().T).bfloat16(),
                rtol=0,
                atol=0,
            )
            yield {
                "n": n,
                "bm": bm,
                "bn": bn,
                "bk": bk,
                "warps": warps,
                "us": us,
                "tflops": 2 * n**3 / median(us) / 1e6,
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS / "calibration.json")
    args = parser.parse_args()
    torch.manual_seed(128)
    data = {
        "device": device(),
        "source": digest(__file__),
        "probe": digest(PROBE),
        "triton": triton.__version__,
    }
    for key, rows in (
        ("read", bandwidth()),
        ("wmma", compute()),
        ("dot", (dot(131072, a, it) for a in (2, 4, 8, 16, 32) for it in (256, 1024))),
        ("dense", dense()),
    ):
        data[key] = list(rows)
        print(
            key,
            [round(x.get("gbps", x.get("tflops")), 2) for x in data[key]],
            flush=True,
        )
        args.out.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
