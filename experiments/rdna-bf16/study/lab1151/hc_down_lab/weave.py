"""Private M256 study: decouple body and tail K phases and K16 ownership."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from lab1201.rdna_linear.local_k import _local_k_at


@dataclass(frozen=True)
class Config:
    shift: int
    tail_shift: int
    contiguous: int
    group_tile_m = 32
    group_tile_n = 64
    waves_k = 4
    first = 0


@flyc.kernel
def _weave(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    S: fx.Constexpr,
    T: fx.Constexpr,
    C: fx.Constexpr,
):
    @fx.struct
    class Main:
        partial: fx.Array[fx.Float32, 8192, 16]

    @fx.struct
    class Last:
        partial: fx.Array[fx.Float32, 2048, 16]

    @fx.union
    class Work:
        main: Main
        last: Last

    work = fx.SharedAllocator().allocate(Work)
    gid = fx.block_idx.x
    if gid >= 32:
        _local_k_at(a, b, c, 32, 16, 256, 0, C, 4, 1, 3, T, 32, gid + 96, work.last)
    else:
        _local_k_at(a, b, c, 32, 64, 256, 0, C, 4, 1, 3, S, 32, gid, work.main)


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    S: fx.Constexpr,
    T: fx.Constexpr,
    C: fx.Constexpr,
    stream: fx.Stream,
):
    _weave(a, b, c, S, T, C).launch(grid=(40, 1, 1), block=(128, 1, 1), stream=stream)


def parameters(m, c):
    assert m == 256 and c.shift in range(32) and c.tail_shift in range(32)
    assert c.contiguous in (0, 1)
    return c.shift, c.tail_shift, c.contiguous


def compile_kernel(tensors, params, stream):
    args = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    return flyc.compile(_launch, *args, *params, stream, compile_only=True)


_plans = {}


def matmul(a, b, cfg):
    assert a.shape == (256, 8192) and a.is_contiguous()
    assert b.shape == (272, 8192) and b.stride() == (8256, 1)
    assert a.dtype == b.dtype == torch.bfloat16 and a.device == b.device
    params = parameters(len(a), cfg)
    key = a.device, params
    y = a.new_empty((256, 272))
    stream = fx.Stream(torch.cuda.current_stream())
    if key not in _plans:
        assert not torch.cuda.is_current_stream_capturing()
        _plans[key] = compile_kernel((a, b, y), params, stream)
    _plans[key](a, b, y, *params, stream)
    return y
