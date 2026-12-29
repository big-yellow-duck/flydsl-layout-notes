"""Shared launch rules for dynamic gfx1201 projection kernels."""

import flydsl.compiler as flyc
import torch

_COMPILED = {}


def projection_shape(a, b):
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.size(1) != b.size(1)
        or a.dtype != torch.bfloat16
        or b.dtype != a.dtype
        or not a.is_cuda
        or a.device != b.device
        or torch.version.hip is None
    ):
        raise ValueError("Expected BF16 [M,K] and [N,K] on one ROCm device")
    if (
        torch.cuda.get_device_properties(a.device).gcnArchName.split(":")[0]
        != "gfx1201"
    ):
        raise ValueError("This projection targets gfx1201")
    if any(
        not t.is_contiguous()
        or t.data_ptr() % 16
        or t.is_neg()
        or t.stride(0) != t.size(1)
        for t in (a, b)
    ):
        raise ValueError("Expected aligned contiguous rows")
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        raise ValueError("This projection is for inference only")
    m, k = a.shape
    n = b.size(0)
    if min(m, n, k) <= 0:
        raise ValueError("Empty projection")
    return m, n, k


def slabs(a, b, c, bm, bn):
    # Each bounded BF16 buffer must stay below 2 GiB, including a partial tile.
    # A view of C retains the original pitch when weights need several launches.
    limit = 2**30 - 1
    m, n = c.shape
    k = a.size(1)
    if max(bm * n, bm * k, bn * k) > limit:
        raise ValueError("One tile exceeds the buffer address range")
    rows = 1 << ((limit // max(n, k)).bit_length() - 1)
    rows = max(1, rows // bm) * bm
    cols = limit // k // bn * bn
    for row in range(0, m, rows):
        for col in range(0, n, cols):
            yield (
                a[row : row + rows],
                b[col : col + cols],
                c[row : row + rows, col : col + cols],
            )


def execute(launch, tensors, constants, stream, align_n, align_k, static_m=False):
    # Actual pitches can change between calls. Keep only their guaranteed
    # divisibility static. A dot kernel also unrolls its M loop.
    key = (launch, tensors[0].device, constants, align_n, align_k)
    if key not in _COMPILED:
        a, b, c = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
        if static_m:
            a.mark_shape_dynamic(1, align_k)
            c.mark_shape_dynamic(1, align_n)
        else:
            a.mark_shape_dynamic([0, 1], [1, align_k])
            c.mark_shape_dynamic([0, 1], [1, align_n])
        b.mark_shape_dynamic([0, 1], [align_n, align_k])
        a.mark_stride_dynamic(0, align_k)
        b.mark_stride_dynamic(0, align_k)
        c.mark_stride_dynamic(0, align_n)
        _COMPILED[key] = flyc.compile(launch, a, b, c, *constants, stream)
    _COMPILED[key](*tensors, *constants, stream)
