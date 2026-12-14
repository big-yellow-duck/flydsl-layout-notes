"""BF16 weight workspace for the large-M comparison. Each thread decodes K16."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from solution import _load_multiplier, _lookup, _scale_value


@flyc.kernel
def _expand(
    packed: fx.Tensor,
    scales: fx.Tensor,
    factor: fx.Tensor,
    dense: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    panels: fx.Constexpr,
    threads: fx.Constexpr,
):
    # The two measured projections have complete N64 x K64 panels.
    group = fx.block_idx.x * threads + fx.thread_idx.x
    groups = k // 16
    if group < n * groups:
        if fx.const_expr(panels):
            panel_id = group // 256
            row = panel_id // (k // 64) * 64 + (group % 256) // 4
            g = panel_id % (k // 64) * 4 + group % 4
        else:
            row = group // groups
            g = group % groups
        # Both input layouts place eight weight bytes and one scale per group.
        weights = fx.make_view(
            fx.get_iter(packed), fx.make_layout((n * groups, 8), (8, 1))
        )
        blocks = fx.make_view(
            fx.get_iter(scales), fx.make_layout((n * groups, 1), (1, 1))
        )
        src = fx.slice(weights, (group, None))
        scale_src = fx.slice(blocks, (group, None))
        codes = fx.make_fragment_like(src)
        scale = fx.make_fragment_like(scale_src)
        fx.copy(fx.make_copy_atom(fx.UniversalCopy(64), fx.Uint8), src, codes)
        fx.copy(fx.make_copy_atom(fx.UniversalCopy(8), fx.Uint8), scale_src, scale)
        multiplier = _scale_value(fx.Int32(scale[0]) & 255) * _load_multiplier(factor)
        dst = fx.flat_divide(dense, (1, 8))
        words = codes.load().bitcast(fx.Uint32)
        for i in fx.range_constexpr(2):
            lo, hi = _lookup(fx.Uint32(words[i]))
            pair = fx.make_rmem_tensor(2, fx.Uint32)
            if fx.const_expr(panels):
                pair[0] = lo
                pair[1] = hi
            else:
                # Interleave the adjacent checkpoint low/high nibbles.
                pair[0] = fx.Uint32(fx.rocdl.perm_b32(hi, lo, fx.Uint32(0x05010400)))
                pair[1] = fx.Uint32(fx.rocdl.perm_b32(hi, lo, fx.Uint32(0x07030602)))
            values = pair.load().bitcast(fx.Uint8)
            result = fx.make_rmem_tensor(8, fx.BFloat16)
            for j in fx.range_constexpr(8):
                value = _scale_value(fx.Int32(values[j]) & 255)
                result[j] = (value * multiplier).to(fx.BFloat16)
            target = fx.slice(dst, (0, None, row, g * 2 + i))
            fx.copy(
                fx.make_copy_atom(fx.UniversalCopy(128), fx.BFloat16), result, target
            )


@flyc.jit
def _launch_expand(
    packed,
    scales,
    factor,
    dense,
    n: fx.Constexpr,
    k: fx.Constexpr,
    panels: fx.Constexpr,
    threads: fx.Constexpr,
    stream: fx.Stream,
):
    _expand(packed, scales, factor, dense, n, k, panels, threads).launch(
        grid=(fx.ceildiv(n * (k // 16), threads).value, 1, 1),
        block=(threads, 1, 1),
        stream=stream,
    )


def expand(inputs, dense, threads):
    packed, scales, factor = inputs
    n, k = dense.shape
    if (
        n % 64
        or k % 64
        or packed.numel() != n * k // 2
        or scales.numel() != n * k // 16
    ):
        raise ValueError("Expected complete N64/K64 projection panels")
    _launch_expand(
        packed,
        scales,
        factor,
        dense,
        n,
        k,
        packed.ndim == 4,
        threads,
        fx.Stream(torch.cuda.current_stream()),
    )
