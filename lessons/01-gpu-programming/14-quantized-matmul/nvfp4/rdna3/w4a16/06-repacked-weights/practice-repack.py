"""Prepare channel-paired NVFP4 weights at load time."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RepackedWeights:
    packed: torch.Tensor
    scales: torch.Tensor
    channels: int
    k: int | None = None
    palette: torch.Tensor | None = None  # [256,4] int32, one 16-byte row per scale


def _tile_groups(rows, width):
    n, columns = rows.shape
    if n % 64 or columns % width:
        rows = torch.nn.functional.pad(rows, (0, (-columns) % width, 0, (-n) % 64))
    n_tiles, k_tiles = rows.shape[0] // 64, rows.shape[1] // width
    return (
        rows.reshape(n_tiles, 64, k_tiles, width)
        .transpose(1, 2)
        .clone(memory_format=torch.contiguous_format)
    )


def _scale_palette(tensor_scale, scale_is_divisor):
    # Row i contains the low bytes of eight BF16 magnitudes, then the high bytes.
    device = tensor_scale.device
    block = torch.arange(256, device=device).byte().view(torch.float8_e4m3fn).float()
    code = torch.arange(8, device=device, dtype=torch.int32)
    levels = torch.where(
        code < 2, code * 0.5, torch.ldexp(1 + (code % 2) * 0.5, code // 2 - 1)
    )
    multiplier = tensor_scale.reciprocal() if scale_is_divisor else tensor_scale
    scaled = ((block[:, None] * levels) * multiplier).bfloat16()
    return (
        scaled.view(torch.uint8)
        .reshape(256, 8, 2)
        .transpose(1, 2)
        .contiguous()
        .view(torch.int32)
        .reshape(256, 4)
    )


def repack_nvfp4_weights(packed, scales, tensor_scale=None, *, scale_is_divisor=False):
    """Bind a fixed layer scale for tiled inference, or pair channels for a runtime scale."""
    if not isinstance(packed, torch.Tensor) or not isinstance(scales, torch.Tensor):
        raise TypeError("packed and scales must be tensors")
    if packed.dtype != torch.uint8 or scales.dtype not in (
        torch.uint8,
        torch.float8_e4m3fn,
    ):
        raise TypeError("expected uint8 weights and E4M3FN scale bytes")
    if packed.device != scales.device or packed.ndim != 2 or scales.ndim != 2:
        raise ValueError("expected two matrices on the same device")
    n, half_k = packed.shape
    if min(n, half_k) < 1 or half_k % 8 or scales.shape != (n, half_k // 8):
        raise ValueError("expected [N,K/2] packed weights and [N,K/16] block scales")
    scales = scales.view(torch.uint8)
    if tensor_scale is not None:
        if (
            not isinstance(tensor_scale, torch.Tensor)
            or tensor_scale.device != packed.device
            or tensor_scale.dtype != torch.float32
            or tensor_scale.shape not in ((), (1,))
            or tensor_scale.layout != torch.strided
            or tensor_scale.is_neg()
        ):
            raise ValueError("expected a colocated FP32 scalar or length-one tensor")
        if torch.is_grad_enabled() and tensor_scale.requires_grad:
            raise RuntimeError("weight preparation does not support autograd")
        return RepackedWeights(
            _tile_groups(packed, 32),
            _tile_groups(scales, 4),
            n,
            2 * half_k,
            _scale_palette(tensor_scale, scale_is_divisor),
        )
    if scale_is_divisor:
        raise ValueError("scale_is_divisor requires a tensor scale")
    extra = (-n) % 8
    if extra:
        packed = torch.nn.functional.pad(packed, (0, 0, 0, extra))
        scales = torch.nn.functional.pad(scales, (0, 0, 0, extra))
    even, odd = packed.T[:, 0::2], packed.T[:, 1::2]  # noqa: F841 (practice TODOs)
    # TODO 1. Pair the low K nibbles from adjacent channels.
    low_k = None
    if low_k is None:
        raise NotImplementedError("Fill in low_k.")
    # TODO 2. Pair the high K nibbles from the same two channels.
    high_k = None
    if high_k is None:
        raise NotImplementedError("Fill in high_k.")
    channel_pairs = torch.stack((low_k, high_k), dim=1).reshape(2 * half_k, -1)
    scale_rows = scales.T.clone(memory_format=torch.contiguous_format)
    return RepackedWeights(channel_pairs, scale_rows, n)


def _check_repack():
    n, k = 9, 32
    packed = torch.arange(n * k // 2).reshape(n, k // 2).byte()
    scales = torch.arange(n * k // 16).reshape(n, k // 16).byte()
    result = repack_nvfp4_weights(packed, scales)
    for channel in range(n):
        original = torch.stack(
            (packed[channel] & 15, packed[channel] >> 4), dim=1
        ).flatten()
        restored = (result.packed[:, channel // 2] >> (4 * (channel % 2))) & 15
        assert torch.equal(original, restored)
    assert torch.equal(result.scales[:, :n], scales.T)
    assert torch.all(result.packed[:, n // 2] < 16)
    assert torch.count_nonzero(result.packed[:, n // 2 + 1 :]) == 0
    assert torch.count_nonzero(result.scales[:, n:]) == 0

    # Recover the checkpoint from a partially occupied tile on both axes.
    n, k = 65, 80
    packed = torch.arange(n * k // 2).reshape(n, k // 2).byte()
    scales = torch.arange(n * k // 16).reshape(n, k // 16).byte()
    tiled = repack_nvfp4_weights(
        packed, scales, torch.tensor(2.0), scale_is_divisor=True
    )
    for blocks, original in ((tiled.packed, packed), (tiled.scales, scales)):
        rows = blocks.transpose(1, 2).reshape(128, -1)
        assert torch.equal(rows[:n, : original.shape[1]], original)
        assert not rows[n:].any() and not rows[:, original.shape[1] :].any()


def solve():
    _check_repack()
    return "All nibbles, scale bytes, and tiled tails match the checkpoint."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from error
