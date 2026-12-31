"""Read K16 WMMA partials for the gfx1151 scalar gate and diagnose a stock split.

The one-row scalar weight is broadcast across the B tile. Recording the
whole FP32 fragment also tests the broadcast and the row mapping.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch


@flyc.kernel
def _scalar_partials(x: fx.Tensor, w: fx.Tensor, y: fx.Tensor, CHUNK: fx.Constexpr):
    wave = fx.block_idx.x
    lane = fx.thread_idx.x
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(x, max_size=False), (16, 16))
    bw = fx.rocdl.make_buffer_tensor(w, max_size=False)
    bv = fx.flat_divide(
        fx.make_view(fx.get_iter(bw), fx.make_layout((16, 2048), (0, 1))), (16, 16)
    )
    cv = fx.flat_divide(fx.rocdl.make_buffer_tensor(y, max_size=False), (16, 16))
    dst = fx.slice(cv, (None, None, wave, 0))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 0, 0)))
    thr = mma.thr_slice(lane)
    move = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    ac = fx.make_tiled_copy_A(move, mma).get_slice(lane)
    bc = fx.make_tiled_copy_B(move, mma).get_slice(lane)
    fa = thr.make_fragment_A(fx.slice(av, (None, None, 0, 0)))
    fb = thr.make_fragment_B(fx.slice(bv, (None, None, 0, 0)))
    ad = ac.retile(fa)
    bd = bc.retile(fb)
    acc = thr.make_fragment_C(dst)
    acc.fill(0)

    def step_pair(s):
        for t in fx.range_constexpr(2):
            step = s * 2 + t
            k = (step // CHUNK * 4 + wave) * CHUNK + step % CHUNK
            fx.copy(move, ac.partition_S(fx.slice(av, (None, None, 0, k))), ad)
            fx.copy(move, bc.partition_S(fx.slice(bv, (None, None, 0, k))), bd)
            fx.gemm(atom, acc, fa, fb, acc)

    for s in range(16):
        step_pair(s)

    store = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), fx.Float32)
    cp = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    fx.copy(store, cp.retile(acc), cp.partition_D(dst))


@flyc.jit
def _launch(
    x: fx.Tensor, w: fx.Tensor, y: fx.Tensor, CHUNK: fx.Constexpr, stream: fx.Stream
):
    _scalar_partials(x, w, y, CHUNK).launch(
        grid=(4, 1, 1), block=(32, 1, 1), stream=stream
    )


def build(x, w, y, chunk, stream):
    assert 1 <= x.shape[0] <= 16 and tuple(x.shape[1:]) == (2048,) and x.is_contiguous()
    assert w.shape == (1, 2048) and w.stride() == (2112, 1)
    assert y.shape == (64, 16) and y.is_contiguous() and y.dtype == torch.float32
    assert x.dtype == w.dtype == torch.bfloat16
    assert chunk in (1, 2, 4, 8, 16, 32)
    inputs = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in (x, w, y)]
    return flyc.compile(_launch, *inputs, chunk, stream, compile_only=True)


def offline():
    from contextlib import nullcontext
    from unittest.mock import patch

    from lab1151.isa import inspect_code

    with (
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(torch.cuda, "current_stream", return_value=None),
    ):
        x = torch.empty((8, 2048), dtype=torch.bfloat16)
        w = torch.empty((1, 2112), dtype=torch.bfloat16)[:, :2048]
        y = torch.empty((64, 16), dtype=torch.float32)
        for chunk in (2, 1, 4, 8, 16, 32):
            obj = build(x, w, y, chunk, fx.Stream(None))
            print(chunk, inspect_code(obj), flush=True)


if __name__ == "__main__":
    offline()
