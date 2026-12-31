"""Measure sustained BF16 WMMA with register reuse and verified FP32 outputs.

Each wave loads one A and B fragment once, then repeats its product over the
same accumulators. This deliberately removes most memory traffic. Compare the
measured sustained rate against full GEMMs on the same device and power mode.
"""

import argparse, json, random, statistics, time
from pathlib import Path
from importlib.metadata import version
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx


@flyc.kernel
def _wave_roof(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    ROWS: fx.Constexpr,
    TIMES: fx.Constexpr,
    U: fx.Constexpr,
):
    lane = fx.thread_idx.x
    row = fx.block_idx.x % ROWS
    col = fx.block_idx.x // ROWS
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (BM, 16))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (BN, 16))
    cv = fx.flat_divide(fx.rocdl.make_buffer_tensor(c, max_size=False), (BM, BN))
    aa = fx.slice(av, (None, None, row, 0))
    bb = fx.slice(bv, (None, None, col, 0))
    cc = fx.slice(cv, (None, None, row, col))
    load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 0, 0)))
    thr = mma.thr_slice(lane)
    ar = thr.make_fragment_A(aa)
    br = thr.make_fragment_B(bb)
    acc = thr.make_fragment_C(cc)
    ca = fx.make_tiled_copy_A(load, mma).get_slice(lane)
    cb = fx.make_tiled_copy_B(load, mma).get_slice(lane)
    fx.copy(load, ca.partition_S(aa), ca.retile(ar))
    fx.copy(load, cb.partition_S(bb), cb.retile(br))
    acc.fill(0)
    for _ in range(TIMES // U):
        for j in fx.range_constexpr(U):
            fx.gemm(atom, acc, ar, br, acc)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), fx.Float32)
    copies = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    fx.copy(store, copies.retile(acc), copies.partition_D(cc))


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    SIZE: fx.Constexpr,
    TIMES: fx.Constexpr,
    U: fx.Constexpr,
    stream: fx.Stream,
):
    _wave_roof(a, b, c, BM, BN, SIZE // BM, TIMES, U).launch(
        grid=(SIZE // BM * (SIZE // BN), 1, 1), block=(32, 1, 1), stream=stream
    )


def measure(g, rep):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    for _ in range(rep):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / rep / 1000


def build(a, b, c, ref, bm, bn, t, u):
    size = len(a)
    const = bm, bn, size, t, u
    stream = fx.Stream(torch.cuda.current_stream())
    ts = [flyc.from_torch_tensor(x, use_32bit_stride=True) for x in (a, b, c)]
    op = flyc.compile(_launch, *ts, *const, stream)
    op(a, b, c, *const, stream)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        op(a, b, c, *const, stream)
    c.fill_(float("nan"))
    g.replay()
    # BF16 WMMA can have small accumulation-rounding differences from the
    # ordinary SGEMM. With small integer inputs every correct sum is an integer.
    error = float((ref.round() * t - c).abs().max())
    assert error < 0.5, (bm, bn, t, u, error)
    return g, error


def main(args):
    props = torch.cuda.get_device_properties(0)
    torch.manual_seed(37297)
    size = args.size
    a, b = [
        torch.randint(-4, 5, (size, 16), device="cuda").bfloat16() for _ in range(2)
    ]
    c = torch.empty((size, size), device="cuda", dtype=torch.float32)
    ref = a.float() @ b.float().T
    order = [
        (16, 16, 8),
        (16, 32, 4),
        (32, 32, 2),
        (32, 32, 4),
        (32, 64, 2),
        (64, 64, 1),
    ]
    jobs, errors = {}, {}
    for t in (256, 1024):
        for bm, bn, u in order:
            jobs[bm, bn, t, u], errors[bm, bn, t, u] = build(a, b, c, ref, bm, bn, t, u)
    stats = {k: [] for k in jobs}
    keys = list(jobs)
    rng = random.Random(4199)
    rounds = args.rounds
    for r in range(rounds + 3):
        rng.shuffle(keys)
        for key in keys:
            us = measure(jobs[key], 4096 // key[2])
            if r >= 3:
                stats[key].append(us)
    with args.out.open("x") as f:
        for (bm, bn, t, u), samples in stats.items():
            med = statistics.median(samples)
            rate = 2 * size * size * 16 * t / (med * 1e6)
            row = dict(
                device=str(props),
                torch=torch.__version__,
                flydsl=version("flydsl"),
                m=size,
                n=size,
                tile_m=bm,
                tile_n=bn,
                times=t,
                unroll=u,
                us=med,
                samples=samples,
                max_abs_error=errors[bm,bn,t,u],
                tflops=rate,
            )
            print(json.dumps(row, allow_nan=False), file=f)
            print(bm, bn, t, u, round(med, 2), round(rate, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--size", type=int, default=2048)
    p.add_argument("--rounds", type=int, default=17)
    args = p.parse_args()
    assert args.size % 64 == 0 and 64 <= args.size <= 8192
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        main(args)
