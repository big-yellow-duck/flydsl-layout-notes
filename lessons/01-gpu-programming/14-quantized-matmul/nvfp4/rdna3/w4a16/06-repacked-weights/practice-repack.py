"""Prepare split-nibble NVFP4 tiles on CPU."""

from dataclasses import dataclass

import torch

GROUP_K = 16
TILE_N, TILE_K = 64, 64


@dataclass(frozen=True)
class RepackedWeights:
    packed: torch.Tensor
    scales: torch.Tensor
    channels: int
    k: int
    tables: torch.Tensor


def _tile_groups(rows, width):
    n, columns = rows.shape
    if n % TILE_N or columns % width:
        rows = torch.nn.functional.pad(rows, (0, (-columns) % width, 0, (-n) % TILE_N))
    n_tiles = rows.shape[0] // TILE_N
    k_tiles = rows.shape[1] // width
    channel_first_tiles = rows.reshape(n_tiles, TILE_N, k_tiles, width)
    tiles = channel_first_tiles.transpose(1, 2)
    return tiles.clone(memory_format=torch.contiguous_format)


def _check_tensor(name, tensor, dtype, rank, device):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if (
        tensor.ndim != rank
        or tensor.device != device
        or tensor.layout != torch.strided
        or not tensor.is_contiguous()
        or tensor.is_neg()
    ):
        raise ValueError(f"{name} must be a contiguous rank-{rank} tensor on {device}")
    if torch.is_grad_enabled() and tensor.requires_grad:
        raise RuntimeError("NVFP4 dequantization does not support autograd")


def repack_nvfp4_weights(packed, scales, tensor_scale, *, scale_is_divisor=False):
    """Prepare split-nibble panels and both production lookup tables."""
    if not isinstance(packed, torch.Tensor):
        raise TypeError("packed must be a uint8 tensor")
    device = packed.device
    _check_tensor("packed", packed, torch.uint8, 2, device)
    if isinstance(scales, torch.Tensor) and scales.dtype == torch.float8_e4m3fn:
        scales = scales.view(torch.uint8)
    _check_tensor("scales", scales, torch.uint8, 2, device)
    if not isinstance(tensor_scale, torch.Tensor) or tensor_scale.shape not in (
        (),
        (1,),
    ):
        raise ValueError("tensor_scale must be an FP32 scalar or length-one tensor")
    _check_tensor(
        "tensor_scale", tensor_scale, torch.float32, tensor_scale.ndim, device
    )

    n, half_k = packed.shape
    k = 2 * half_k
    if min(n, k) <= 0 or k % GROUP_K or scales.shape != (n, k // GROUP_K):
        raise ValueError(
            "expected [N,K/2] weights and [N,K/16] scales with complete K16 groups"
        )
    multiplier = tensor_scale.reciprocal() if scale_is_divisor else tensor_scale
    words = packed.reshape(*packed.shape[:-1], -1, 4)
    b0, b1, b2, b3 = words.unbind(-1)  # noqa: RUF059
    # TODO 1. Combine the codes at K0 and K4.
    first_byte = None
    if first_byte is None:
        raise NotImplementedError("Fill in first_byte.")
    # TODO 2. Combine the codes at K1 and K5.
    second_byte = None
    if second_byte is None:
        raise NotImplementedError("Fill in second_byte.")
    split_nibbles = torch.stack(
        (
            first_byte,
            second_byte,
            (b1 & 15) | (b3 << 4),
            (b1 >> 4) | (b3 & 240),
        ),
        dim=-1,
    ).reshape_as(packed)

    block_scales = torch.arange(256, device=packed.device, dtype=torch.int32)
    block_scales = block_scales.to(torch.uint8).view(torch.float8_e4m3fn).float()
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6], device=packed.device, dtype=torch.float32
    )
    values = (block_scales * multiplier).reshape(256, 1) * levels
    tables = (
        torch.stack(
            (
                values.to(torch.bfloat16).view(torch.uint8),
                values.to(torch.float16).view(torch.uint8),
            )
        )
        .view(2, 256, 8, 2)
        .transpose(2, 3)
        .contiguous()
    )
    return RepackedWeights(
        _tile_groups(split_nibbles, TILE_K // 2),
        _tile_groups(scales, TILE_K // GROUP_K),
        n,
        k,
        tables.view(torch.int32).view(2, 256, 4),
    )


def _check_repack():
    packed = torch.tensor(
        [[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8
    )
    packed = torch.cat((packed, packed.flip(1)))
    expected = torch.tensor(
        [
            [0x40, 0x51, 0x62, 0x73, 0xC8, 0xD9, 0xEA, 0xFB],
            [0xAE, 0xBF, 0x8C, 0x9D, 0x26, 0x37, 0x04, 0x15],
        ],
        dtype=torch.uint8,
    )
    scales = torch.tensor([[0x3C], [0xB8]], dtype=torch.uint8)
    prepared = repack_nvfp4_weights(packed, scales, torch.tensor(0.5))
    assert prepared.packed.shape == (1, 1, 64, 32)
    assert prepared.scales.shape == (1, 1, 64, 4)
    assert prepared.tables.shape == (2, 256, 4)
    torch.testing.assert_close(prepared.packed[0, 0, :2, :8], expected)
    torch.testing.assert_close(prepared.scales[0, 0, :2, :1], scales)
    assert not prepared.packed[0, 0, :, 8:].any()
    assert not prepared.packed[0, 0, 2:].any()
    print("Passed split-nibble repack check.")


if __name__ == "__main__":
    try:
        _check_repack()
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
