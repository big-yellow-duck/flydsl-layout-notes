"""Measure a 64 x 16 wave's K16 arithmetic with four matched register loops."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm

MODES = ("wmma", "decode", "scale", "both")


def _lookup(word):
    low, high = fx.Uint32(0x3C383000), fx.Uint32(0x4C484440)
    selectors = word & 0x07070707
    first = fx.Uint32(fx.rocdl.perm_b32(high, low, selectors)) | (
        (word & 0x08080808) << 4
    )
    second = fx.Uint32(fx.rocdl.perm_b32(high, low, (word >> 4) & 0x07070707)) | (
        word & fx.Uint32(0x80808080)
    )
    return first, second


def _scale_value(byte):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.cvt.f32.fp8",
            [byte.ir_value(), fx.Int32(0).ir_value()],
            [],
            [],
        )
    )


def _fma(a, b, c):
    if isinstance(a, float):
        return c + a * b
    return fx.Float32(llvm.intr_fma(a.ir_value(), b.ir_value(), c.ir_value()))


def _update(total, partial, scale):
    # TODO 1. Fill in updated. See the lesson README.
    updated = None
    if updated is None:
        raise NotImplementedError("Fill in updated.")
    return updated


@flyc.kernel
def _probe_k16(
    a: fx.Tensor,
    words: fx.Tensor,
    out: fx.Tensor,
    steps: fx.Constexpr,
    decode: fx.Constexpr,
    scaled: fx.Constexpr,
):
    lane = fx.thread_idx.x % 32
    wave = fx.block_idx.x * 4 + fx.thread_idx.x // 32
    a = fx.make_view(fx.get_iter(a), fx.make_layout((64, 16), (16, 1)))
    words = fx.make_view(fx.get_iter(words), fx.make_layout((32, 4), (4, 1)))
    out = fx.make_view(
        fx.get_iter(out),
        fx.make_layout((fx.get_scalar(out.shape[0]), 64, 16), (1024, 16, 1)),
    )
    dst = fx.slice(out, (wave, None, None))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread = mma.thr_slice(lane)
    left = thread.make_fragment_A(a)
    right = thread.make_fragment_B(
        fx.slice(fx.flat_divide(a, (16, 16)), (None, None, 0, 0))
    )
    total = thread.make_fragment_C(dst)
    total.fill(0)
    partial = fx.make_fragment_like(total)
    chunks = fx.flat_divide(a, (1, 8))
    for i in fx.range_constexpr(4):
        src = fx.slice(chunks, (0, None, lane % 16 + i * 16, lane // 16))
        fx.copy(
            fx.make_copy_atom(fx.UniversalCopy(64), fx.Float8E4M3FN),
            src,
            fx.slice(left, (None, i, 0)),
        )
    seed = fx.slice(words, (lane, None))
    regs = fx.make_fragment_like(seed)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy(128), fx.Int32), seed, regs)
    pair = fx.make_rmem_tensor(2, fx.Uint32)
    for step in range(steps):
        # Vary B and the scale in registers so LLVM cannot hoist the conversion.
        bit = fx.Uint32(step) & (fx.Uint32(regs[3]) >> 5)
        if fx.const_expr(decode):
            word = fx.Uint32(regs[0]) ^ (bit * 0x11111111)
            first, second = _lookup(word)
            pair[0] = first
            pair[1] = second
        else:
            pair[0] = fx.Uint32(regs[1]) ^ (bit * 0x04040404)
            pair[1] = fx.Uint32(regs[2]) ^ (bit * 0x04040404)
        right.store(pair.load().bitcast(fx.Float8E4M3FN))
        if fx.const_expr(scaled):
            partial.fill(0)
            fx.gemm(atom, partial, left, right, partial)
            scale = _scale_value(fx.Int32(regs[3]) ^ fx.Int32(bit * 4))
            for slot in fx.range_constexpr(32):
                total[slot] = _update(total[slot], partial[slot], scale)
        else:
            fx.gemm(atom, total, left, right, total)
    store = fx.make_copy_atom(fx.UniversalCopy(32), fx.Float32)
    writer = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    fx.copy(store, writer.retile(total), writer.partition_D(dst))


@flyc.jit
def _launch_probe_k16(
    a,
    words,
    out,
    waves: fx.Constexpr,
    steps: fx.Constexpr,
    decode: fx.Constexpr,
    scaled: fx.Constexpr,
    stream: fx.Stream,
):
    _probe_k16(a, words, out, steps, decode, scaled).launch(
        grid=(waves // 4, 1, 1), block=(128, 1, 1), stream=stream
    )


def probe_k16(a, mode="both", steps=2, waves=4, *, destination=None):
    """Repeat a fixed K16 pattern. Each wave returns a separate FP32 tile."""
    if mode not in MODES or steps < 1 or waves < 4 or waves % 4:
        raise ValueError(
            "Expected a probe mode, positive steps and complete four-wave blocks"
        )
    if (
        a.shape != (64, 16)
        or a.dtype != torch.float8_e4m3fn
        or not a.is_cuda
        or not a.is_contiguous()
    ):
        raise ValueError("Expected contiguous FP8 [64,16] on gfx1201")
    if destination is None:
        destination = torch.empty((waves, 64, 16), device=a.device, dtype=torch.float32)
    if (
        destination.shape != (waves, 64, 16)
        or destination.device != a.device
        or destination.dtype != torch.float32
        or not destination.is_contiguous()
    ):
        raise ValueError("Expected contiguous FP32 [waves,64,16]")
    with torch.cuda.device(a.device):
        seeds = torch.tensor(
            [[0x22222222, 0x38383838, 0x38383838, 0x38]] * 32,
            dtype=torch.int32,
            device=a.device,
        )
        _launch_probe_k16(
            a,
            seeds,
            destination,
            waves,
            steps,
            mode in ("decode", "both"),
            mode in ("scale", "both"),
            fx.Stream(torch.cuda.current_stream()),
        )
    return destination


def solve():
    checkpoint = _update(16.0, 24.0, 1.5)
    assert checkpoint == 52.0
    a = (
        (torch.arange(64)[:, None] % 4 + 1)
        .expand(64, 16)
        .contiguous()
        .to(torch.float8_e4m3fn)
        .cuda()
    )
    for mode in MODES:
        out = probe_k16(a, mode)
        expected = a.float().sum(1)[:, None] * (
            3.25 if mode in ("scale", "both") else 2.5
        )
        torch.testing.assert_close(out, expected.expand_as(out), rtol=0, atol=0)
        assert out[0, 0, 0].item() == (
            checkpoint if mode in ("scale", "both") else 40.0
        )
    torch.cuda.synchronize()
    return "K16 groups give 40 unscaled and 52 scaled at [0,0,0]."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
