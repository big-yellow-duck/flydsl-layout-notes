# SPDX-License-Identifier: MIT
"""Dense MXFP4, M=1. Adapted from ROCm/aiter fa5432ae (dot2.py)."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr.typing import Vector

M, N, K = 1, 5120, 5120
MX_BLOCK_K = 32


@dataclass(frozen=True)
class RepackedWeights:
    words: torch.Tensor  # split-nibble uint8 [K/8, N, 4]
    scales: torch.Tensor  # uint8 [K/32, N]


def repack_mxfp4_weights(packed, scales):
    """Prepare reusable contiguous copies on the checkpoint tensors' device."""
    if not isinstance(packed, torch.Tensor) or not isinstance(scales, torch.Tensor):
        raise TypeError("packed and scales must be tensors")
    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise TypeError("packed and scales must be uint8")
    if packed.device != scales.device or packed.ndim != 2 or scales.ndim != 2:
        raise ValueError("expected two matrices on the same device")
    n, packed_k = packed.shape
    if min(n, packed_k) < 1 or packed_k % 16 or scales.shape != (n, packed_k // 16):
        raise ValueError(
            "expected checkpoint shapes [N,K/2] and [N,K/32] with complete scale groups"
        )
    channel_words = packed.reshape(n, packed_k // 4, 4)
    codes = torch.stack((channel_words & 15, channel_words >> 4), dim=-1).flatten(-2)
    split_words = codes[..., :4] | (codes[..., 4:] << 4)
    word_major = split_words.permute(1, 0, 2)
    scale_major = scales.transpose(0, 1)
    return RepackedWeights(
        word_major.clone(memory_format=torch.contiguous_format),
        scale_major.clone(memory_format=torch.contiguous_format),
    )


def _bf16_tables(scale_byte, select_bias=False):
    # The BF16 exponent field for codes 1..7 is scale plus [-1, 0, 0, 1, 1, 2, 2].
    # Code zero has zero in both byte tables. Codes 3, 5 and 7 set fraction bit 6.
    scale = scale_byte.to(fx.Uint32)
    parity = scale & 1
    high_base = scale >> 1
    odd = parity != 0
    low_first = odd.select(fx.Uint32(0xC0800000), fx.Uint32(0x40008000))
    low_last = odd.select(fx.Uint32(0xC0804000), fx.Uint32(0x4000C080))
    if select_bias:
        # Reuse the parity predicate to select both packed exponent offsets.
        # This saves VALU instructions in the selected K32 schedules.
        high_first = high_base * 0x01010100 - odd.select(fx.Uint32(0), fx.Uint32(0x100))
        high_last = high_base * 0x01010101 + odd.select(
            fx.Uint32(0x01010101), fx.Uint32(0x01010000)
        )
    else:
        high_first = high_base * 0x01010100 - ((1 - parity) << 8)
        high_last = (high_base + 1) * 0x01010101 - (1 - parity) * 0x00000101
    return low_first, low_last, high_first, high_last


def _register_bf16_tables(scale_byte):
    # Correct the normal byte tables at the five exceptional scale bytes.
    # Reuse them for all words in this lane's scale slot.
    low_first, low_last, high_first, high_last = _bf16_tables(scale_byte)
    low_first = (scale_byte == 0).select(fx.Uint32(0x60402000), low_first)
    low_first = (scale_byte == 1).select(fx.Uint32(0xC0804000), low_first)
    high_first = (scale_byte == 0).select(fx.Uint32(0), high_first)
    low_last = (scale_byte == 253).select(fx.Uint32(0x80804000), low_last)
    low_last = (scale_byte == 254).select(fx.Uint32(0x80808080), low_last)
    high_last = (scale_byte == 254).select(fx.Uint32(0x7F7F7F7F), high_last)
    nan_scale = scale_byte == 255
    return (
        nan_scale.select(fx.Uint32(0xC0C0C0C0), low_first),
        nan_scale.select(fx.Uint32(0xC0C0C0C0), low_last),
        nan_scale.select(fx.Uint32(0x7F7F7F7F), high_first),
        nan_scale.select(fx.Uint32(0x7F7F7F7F), high_last),
    )


def _lookup_bf16_pairs(codes, low_first, low_last, high_first, high_last):
    selectors = codes & 0x07070707
    low_bytes = fx.Uint32(fx.rocdl.perm_b32(low_last, low_first, selectors))
    high_bytes = fx.Uint32(fx.rocdl.perm_b32(high_last, high_first, selectors))
    signed_high_bytes = high_bytes | ((codes & 0x08080808) << 4)
    # Interleave byte planes into two dwords, each containing two BF16 values.
    return (
        fx.Uint32(
            fx.rocdl.perm_b32(signed_high_bytes, low_bytes, fx.Uint32(0x05010400))
        ),
        fx.Uint32(
            fx.rocdl.perm_b32(signed_high_bytes, low_bytes, fx.Uint32(0x07030602))
        ),
    )


def _decode_bf16_word(split_word, tables):
    first = _lookup_bf16_pairs(split_word, *tables)
    last = _lookup_bf16_pairs(split_word >> 4, *tables)
    return Vector.from_elements([*first, *last], fx.Uint32).bitcast(fx.BFloat16)


_BUF_COPY_ATOM = {
    16: fx.rocdl.BufferCopy128b,
    8: fx.rocdl.BufferCopy64b,
    4: fx.rocdl.BufferCopy32b,
    2: fx.rocdl.BufferCopy16b,
    1: fx.rocdl.BufferCopy8b,
}


def buf_copy_atom(unit_bytes, elem=fx.Int32, cache_modifier=0):
    """Select the buffer instruction width and its gfx1151 cache policy."""
    if unit_bytes not in _BUF_COPY_ATOM:
        raise ValueError(
            f"unit_bytes {unit_bytes} is not a buffer access width; "
            f"expected one of {sorted(_BUF_COPY_ATOM)}"
        )
    return fx.make_copy_atom(_BUF_COPY_ATOM[unit_bytes](cache_modifier), elem)


def _buf_copy_slice(buffer, index, unit_elems):
    if unit_elems == 1:
        grouped = fx.logical_divide(buffer, fx.make_layout(1, 1))
        return fx.slice(grouped, (None, index))
    return fx.slice(buffer, (index, None))


def buf_copy_load(buffer, index, elem=fx.Int32, unit_elems=1, cache_modifier=0):
    """Load one vector unit, preserving an explicit buffer cache policy."""
    fragment = fx.make_rmem_tensor(unit_elems, elem)
    fx.copy(
        buf_copy_atom(
            unit_elems * (elem.width // 8), elem, cache_modifier=cache_modifier
        ),
        _buf_copy_slice(buffer, index, unit_elems),
        fragment,
    )
    value = Vector(fragment.load())
    return value[0] if unit_elems == 1 else value


def buf_copy_store(buffer, index, value, elem=fx.Int32, unit_elems=1, cache_modifier=0):
    """Store one vector unit, preserving an explicit buffer cache policy."""
    fragment = fx.make_rmem_tensor(unit_elems, elem)
    fragment.store(
        Vector.from_elements([value], elem) if unit_elems == 1 else Vector(value)
    )
    fx.copy(
        buf_copy_atom(
            unit_elems * (elem.width // 8), elem, cache_modifier=cache_modifier
        ),
        fragment,
        _buf_copy_slice(buffer, index, unit_elems),
    )


def _buffer(tensor, elements, width=1):
    # The exact shape is known. Bound the descriptor without recomputing
    # the byte count from runtime strides on each wave.
    nbytes = elements * (tensor.element_type.width // 8)
    buf = fx.rocdl.make_buffer_tensor(tensor, num_records_bytes=nbytes)
    layout = (
        fx.make_layout(elements, 1)
        if width == 1
        else fx.make_layout((elements // width, width), (width, 1))
    )
    return fx.make_view(fx.get_iter(buf), layout)


def _dot2(a, b, i, acc):
    pair = [2 * i, 2 * i + 1]
    # This intrinsic emits
    # v_dot2_f32_bf16 on gfx1151 without converting either input to FP16.
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(
            fx.Float32.ir_type,
            a.shuffle(a, pair),
            b.shuffle(b, pair),
            acc.ir_value(),
            clamp=False,
        )
    )


def _scale_group(part, index, waves):
    # TODO 1. Interleave K32 groups across waves.
    result = None
    if result is None:
        raise NotImplementedError("Complete _scale_group.")
    return result


@flyc.kernel
def _gemv_mxfp4_dot2(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    out: fx.Tensor,
    M: fx.Constexpr,
    N: fx.Constexpr,
    K: fx.Constexpr,
):
    COLUMNS = 32
    WAVES = 4
    CACHE = 6

    # Each wave owns one residue class of K32 groups.
    STEPS = K // (32 * WAVES)
    tid = fx.thread_idx.x
    lane = tid % 32
    col = fx.block_idx.x * COLUMNS + tid % COLUMNS
    part = tid // COLUMNS
    words = _buffer(packed, N * K // 2, 4)
    exponents = _buffer(scales, N * K // 32)
    dst = _buffer(out, M * N)
    load = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)

    acc = fx.make_rmem_tensor(1, fx.Float32)
    acc.fill(0)

    def step(index, early=False):
        group = _scale_group(part, index, WAVES)
        policy = 2
        scale = buf_copy_load(exponents, group * N + col, fx.Uint8, 1, policy)
        # The buffer helper returns a signless byte. Widen E8M0 as unsigned.
        tables = _register_bf16_tables(fx.Uint8(scale))
        for w in fx.range_constexpr(4):
            chunk = group * 4 + w
            # For the phased schedule, stream the middle two words in
            # the first two thirds and only the third word thereafter.
            stream_word = w == 2 or (early and w == 1)
            data = buf_copy_load(
                words, chunk * N + col, fx.Uint8, 4, CACHE if stream_word else policy
            )
            decoded = _decode_bf16_word(data.bitcast(fx.Uint32)[0], tables)
            # Every lane in this wave needs the same eight activations.
            src = fx.make_view(fx.get_iter(a) + chunk * 8, fx.make_layout(8, 1))
            regs = fx.make_rmem_tensor(8, fx.BFloat16)
            fx.copy(load, src, regs)
            values = regs.load()
            for i in fx.range_constexpr(4):
                acc[0] = _dot2(values, decoded, i, acc[0])

    boundary = 2 * STEPS // 3
    for it in range(boundary):
        step(it, True)
    for it in range(STEPS - boundary):
        step(it + boundary)

    # Wave zero keeps its own sum. The other three publish one value per lane.
    SIZE = (WAVES - 1) * COLUMNS
    shared = fx.SharedAllocator().allocate(fx.Array[fx.Float32, SIZE, 16]).peek()
    sums = shared.view(fx.make_layout(SIZE, 1))
    if tid >= 32:
        sums[(part - 1) * COLUMNS + lane] = acc[0]
    fx.barrier()
    if tid < 32:
        total = acc[0]
        for wave in fx.range_constexpr(WAVES - 1):
            total = total + sums[wave * COLUMNS + lane]
        buf_copy_store(dst, col, total.to(fx.BFloat16), fx.BFloat16)


@flyc.jit
def _launch(
    a: fx.Tensor, words: fx.Tensor, scales: fx.Tensor, out: fx.Tensor, stream: fx.Stream
):
    _gemv_mxfp4_dot2(a, words, scales, out, M, N, K).launch(
        grid=(N // 32, 1, 1), block=(128, 1, 1), stream=stream
    )


def matmul_mxfp4_repacked(a, prepared, *, out=None):
    """Run this lesson's fixed projection on the current ROCm stream."""
    if (
        not a.is_cuda
        or torch.cuda.get_device_properties(a.device).gcnArchName.split(":")[0]
        != "gfx1151"
    ):
        raise ValueError("This schedule targets gfx1151")
    if out is None:
        out = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)
    for tensor, shape, dtype in (
        (a, (M, K), torch.bfloat16),
        (prepared.words, (K // 8, N, 4), torch.uint8),
        (prepared.scales, (K // 32, N), torch.uint8),
        (out, (M, N), torch.bfloat16),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != a.device
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
        ):
            raise ValueError(
                f"Expected aligned contiguous {dtype} {shape} on {a.device}"
            )
    _launch(
        a,
        prepared.words,
        prepared.scales,
        out,
        fx.Stream(torch.cuda.current_stream(a.device)),
    )
    return out


def solve():
    assert _scale_group(2, 3, 4) == 14
    torch.manual_seed(7)
    a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    packed = torch.randint(256, (N, K // 2), dtype=torch.uint8, device="cuda")
    scales = torch.randint(124, 130, (N, K // 32), dtype=torch.uint8, device="cuda")
    prepared = repack_mxfp4_weights(packed, scales)
    actual = matmul_mxfp4_repacked(a, prepared)
    # Independent reference reads checkpoint nibbles in their original order.
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(N, K)
    dense = levels[(codes & 7).long()] * torch.where(codes < 8, 1, -1)
    dense *= (scales.float() - 127).exp2().repeat_interleave(32, dim=1)
    expected = (a.float() @ dense.T).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.03125)
    print(f"PASS M={M} N={N} K={K}")


if __name__ == "__main__":
    try:
        solve()
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from error
