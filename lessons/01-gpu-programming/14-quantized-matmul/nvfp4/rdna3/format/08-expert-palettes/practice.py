"""Decode checkpoint bytes with a scale lookup and a register lookup."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch


def prepare_palette(factors):
    """One FP32 multiplier per expert for one projection."""
    if factors.ndim != 1 or factors.dtype != torch.float32:
        raise ValueError("Expected FP32 tensor scales [E]")
    keys = torch.arange(256, device=factors.device, dtype=torch.uint8)
    scales = factors[:, None] * keys.view(torch.float8_e4m3fn).float()
    levels = factors.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    values = (scales[..., None] * levels).bfloat16()
    # Match the canonical BF16 NaN for both E4M3FN NaN codes.
    values.view(torch.int16)[:, 127::128] = 0x7FC0

    # _decode_word selects from eight low bytes followed by eight high bytes.
    pairs = values.view(torch.uint8).unflatten(-1, (8, 2))
    packed = pairs.transpose(-2, -1).contiguous().flatten(-2)
    return packed.view(torch.int32)


def _scale_key(byte):
    # TODO 1. Fill in key. See the lesson README.
    key = None
    if key is None:
        raise NotImplementedError("Fill in key.")
    return key


def _selectors(codes):
    # TODO 2. Fill in indices. See the lesson README.
    indices = None
    if indices is None:
        raise NotImplementedError("Fill in indices.")
    return indices


def _permute(hi, lo, selector):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(selector))
    )


def _decode_word(word, palette):
    # Interleave the two nibble streams into selectors for four adjacent K.
    decoded = fx.make_rmem_tensor(4, fx.Uint32)
    for half in fx.range_constexpr(2):
        codes = _permute(word >> 4, word, 0x05010400 + half * 0x02020202)
        indices = _selectors(codes)
        low = _permute(palette[1], palette[0], indices)
        signs = (codes << 4) & 0x80808080
        high = _permute(palette[3], palette[2], indices) ^ signs
        decoded[2 * half] = _permute(high, low, 0x05010400)
        decoded[2 * half + 1] = _permute(high, low, 0x07030602)
    return decoded.load()


@flyc.kernel
def _decode_expert_palette(
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    out: fx.Tensor,
    groups: fx.Constexpr,
):
    # Incoming rows are [E,8G], [E,G], [E,256,4] and [E,16G].
    chunks = fx.flat_divide(packed, (1, 8))
    keys = fx.flat_divide(scales, (1, 1))
    spans = fx.flat_divide(out, (1, 8))
    expert = fx.block_idx.x
    group = fx.block_idx.y * 32 + fx.thread_idx.x
    if group < groups:
        codes = fx.make_rmem_tensor(8, fx.Uint8)
        scale = fx.make_rmem_tensor(1, fx.Uint8)
        entry = fx.make_rmem_tensor(4, fx.Int32)
        fx.copy(
            fx.make_copy_atom(fx.UniversalCopy64b(), fx.Uint8),
            fx.slice(chunks, (0, None, expert, group)),
            codes,
        )
        fx.copy(
            fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8),
            fx.slice(keys, (0, None, expert, group)),
            scale,
        )
        key = _scale_key(fx.Int32(scale[0]))
        row = fx.slice(palette, (expert, key, None))
        fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), row, entry)
        words = codes.load().bitcast(fx.Uint32)
        lut = entry.load().bitcast(fx.Uint32)
        store = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        for slot in fx.range_constexpr(2):
            decoded = fx.make_rmem_tensor(8, fx.BFloat16)
            decoded.store(_decode_word(words[slot], lut).bitcast(fx.BFloat16))
            dest = fx.slice(spans, (0, None, expert, 2 * group + slot))
            fx.copy(store, decoded, dest)


@flyc.jit
def _launch_decode_expert_palette(
    packed,
    scales,
    palette,
    out,
    experts: fx.Constexpr,
    groups: fx.Constexpr,
    stream: fx.Stream,
):
    _decode_expert_palette(packed, scales, palette, out, groups).launch(
        grid=(experts, fx.ceildiv(groups, 32), 1), block=(32, 1, 1), stream=stream
    )


def decode_expert_palette(packed, scales, palette, out=None):
    """Decode one row per expert, with complete groups of 16 weights."""
    if not torch.version.hip or not packed.is_cuda or packed.ndim != 2:
        raise ValueError("Expected a ROCm matrix of packed bytes")
    experts, width = packed.shape
    if not experts or not width or width % 8:
        raise ValueError("Each expert needs complete K16 groups")
    groups = width // 8
    if out is None:
        out = packed.new_empty((experts, 2 * width), dtype=torch.bfloat16)
    for tensor, shape, dtype, alignment in (
        (packed, (experts, width), torch.uint8, 8),
        (scales, (experts, groups), torch.uint8, 1),
        (palette, (experts, 256, 4), torch.int32, 16),
        (out, (experts, 2 * width), torch.bfloat16, 16),
    ):
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"Expected {dtype} with shape {shape}")
        if (
            tensor.device != packed.device
            or not tensor.is_contiguous()
            or tensor.data_ptr() % alignment
        ):
            raise ValueError("Expected aligned contiguous tensors on the same device")
    with torch.cuda.device(packed.device):
        _launch_decode_expert_palette(
            packed,
            scales,
            palette,
            out,
            experts,
            groups,
            fx.Stream(torch.cuda.current_stream()),
        )
    return out


def solve():
    assert _scale_key(-1) == 255
    assert _selectors(0x0F080D05) == 0x07000505
    factors = torch.tensor([0.5, 0.25], device="cuda")
    palette = prepare_palette(factors)
    levels = factors.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    for groups in (2, 256):
        packed = torch.arange(groups * 8, device="cuda").byte().repeat(2, 1)
        packed[:, 0] = 0xD5
        scales = torch.arange(groups, device="cuda").byte().repeat(2, 1)
        if groups == 2:
            scales[:, 0], scales[:, 1] = 0x30, 0x38
        out = decode_expert_palette(packed, scales, palette)
        torch.cuda.synchronize()
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)
        signed = torch.where(codes < 8, 1.0, -1.0) * levels[(codes & 7).long()]
        blocks = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
        expected = (signed * blocks * factors[:, None]).bfloat16()
        torch.testing.assert_close(out, expected, atol=0, rtol=0, equal_nan=True)
        if groups == 2:
            pair = out[1, :2].tolist()
            assert pair == [0.375, -0.375]
    return f"expert 1, k=0..1 = {pair}"


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as exc:
        raise SystemExit(f"Practice not finished: {exc}") from None
