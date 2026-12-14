"""Decode checkpoint-native NVFP4 weights, then multiply in BF16."""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

GROUP_K = 16
WORD_K = 8


@dataclass(frozen=True)
class Config:
    weights_per_lane: int = 8
    block_threads: int = 128


GFX1151_CONFIGS = {
    (2, 32): Config(8, 32),
    (256, 3072): Config(16, 64),
    (1025, 8208): Config(16, 32),
    (5120, 17408): Config(8, 256),
    (17408, 5120): Config(8, 256),
}


def _decode_scale_bits(byte):
    magnitude = byte & 127
    normal_bits = fx.Uint32(0x3C000000) + (magnitude << 20)
    subnormal = (magnitude & 7).to(fx.Float32) * (2.0**-9)
    bits = (magnitude < 8).select(subnormal.bitcast(fx.Uint32), normal_bits)
    sign = (byte & 128) << 24
    return (
        (magnitude == 127)
        .select(fx.Uint32(0x7FC00000), bits | sign)
        .bitcast(fx.Float32)
    )


def _lookup(word):
    # The selected byte supplies FP32 bits 29:22 of the magnitude.
    low, high = fx.Uint32(0xFFFEFC00), fx.Uint32(0x03020100)
    even_codes = word & 0x07070707
    odd_codes = (word >> 4) & 0x07070707
    return (
        fx.Uint32(fx.rocdl.perm_b32(high, low, even_codes)),
        fx.Uint32(fx.rocdl.perm_b32(high, low, odd_codes)),
    )


def _lookup_value(word, magnitudes, slot):
    code = (word >> (4 * slot)) & 15
    byte = (magnitudes[slot % 2] >> (8 * (slot // 2))) & 255
    return ((byte << 22) | ((code & 12) << 28)).bitcast(fx.Float32)


def _copy_lane(atom, source, destination, lane_size, copy_size):
    if copy_size == lane_size:
        fx.copy(atom, source, destination)
    else:
        source_spans = fx.flat_divide(source, (copy_size,))
        destination_spans = fx.flat_divide(destination, (copy_size,))
        for slot in fx.range_constexpr(lane_size // copy_size):
            source_span = fx.slice(source_spans, (None, slot))
            destination_span = fx.slice(destination_spans, (None, slot))
            fx.copy(atom, source_span, destination_span)


@flyc.kernel
def _dequantize_scale_group(
    packed: fx.Tensor,
    scales: fx.Tensor,
    tensor_scale: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    weights_per_lane: fx.Constexpr,
    block_threads: fx.Constexpr,
    packed_bits: fx.Constexpr,
    store_bits: fx.Constexpr,
    scale_is_divisor: fx.Constexpr,
):
    packed_k = k // 2
    scale_k = k // GROUP_K
    packed_view = fx.make_view(
        fx.get_iter(packed), fx.make_layout((n, packed_k), (packed_k, 1))
    )
    scale_view = fx.make_view(
        fx.get_iter(scales), fx.make_layout((n, scale_k), (scale_k, 1))
    )
    output_view = fx.make_view(fx.get_iter(out), fx.make_layout((n, k), (k, 1)))
    tensor_scale_view = fx.make_view(fx.get_iter(tensor_scale), fx.make_layout(1, 1))

    # A flat block ID selects one channel and one K tile.
    block_k = block_threads * weights_per_lane
    blocks_k = fx.ceildiv(k, block_k).value
    block_layout = fx.make_layout((n, blocks_k), (blocks_k, 1))
    flat_block_idx = fx.block_idx.x
    block_coords = fx.idx2crd(flat_block_idx, block_layout)
    block_row = fx.get_scalar(block_coords[0])
    block_col = fx.get_scalar(block_coords[1])

    # Each operand measures the same K tile in its own storage units.
    packed_tiles = fx.flat_divide(packed_view, (1, block_k // 2))
    scale_tiles = fx.flat_divide(scale_view, (1, block_k // GROUP_K))
    output_tiles = fx.flat_divide(output_view, (1, block_k))

    packed_block_view = fx.slice(packed_tiles, (None, None, block_row, block_col))
    scale_block_view = fx.slice(scale_tiles, (None, None, block_row, block_col))
    output_block_view = fx.slice(output_tiles, (None, None, block_row, block_col))

    lane = fx.thread_idx.x
    lane_weight = lane * weights_per_lane
    first_weight = block_col * block_k + lane_weight
    lane_valid = True if k % block_k == 0 else first_weight < k
    if lane_valid:
        bytes_per_lane = weights_per_lane // 2
        scale_slot = lane_weight // GROUP_K

        # Select the lane's packed bytes, scale byte, and BF16 output span.
        packed_lane_tiles = fx.flat_divide(packed_block_view, (1, bytes_per_lane))
        scale_group_tiles = fx.flat_divide(scale_block_view, (1, 1))
        output_lane_tiles = fx.flat_divide(output_block_view, (1, weights_per_lane))

        packed_source = fx.slice(packed_lane_tiles, (0, None, 0, lane))
        scale_source = fx.slice(scale_group_tiles, (0, None, 0, scale_slot))
        output_destination = fx.slice(output_lane_tiles, (0, None, 0, lane))

        packed_register = fx.make_fragment_like(packed_source)
        scale_register = fx.make_fragment_like(scale_source)
        tensor_scale_register = fx.make_fragment_like(tensor_scale_view)
        output_register = fx.make_fragment_like(output_destination)

        packed_atom = fx.make_copy_atom(fx.UniversalCopy(packed_bits), fx.Uint8)
        scale_atom = fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8)
        tensor_scale_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        _copy_lane(
            packed_atom,
            packed_source,
            packed_register,
            bytes_per_lane,
            packed_bits // 8,
        )
        fx.copy(scale_atom, scale_source, scale_register)
        fx.copy(tensor_scale_atom, tensor_scale_view, tensor_scale_register)

        byte = fx.Uint8(scale_register[0]).to(fx.Uint32)
        block_scale = _decode_scale_bits(byte)
        multiplier = fx.Float32(tensor_scale_register[0])
        if scale_is_divisor:
            multiplier = fx.Float32(1.0) / multiplier

        words = packed_register.load().bitcast(fx.Uint32)
        words_per_lane = weights_per_lane // WORD_K
        for word_slot in fx.range_constexpr(words_per_lane):
            word = fx.Uint32(words[word_slot])
            magnitudes = _lookup(word)
            for slot in fx.range_constexpr(WORD_K):
                value = _lookup_value(word, magnitudes, slot)
                output_register[word_slot * WORD_K + slot] = (
                    (value * block_scale) * multiplier
                ).to(fx.BFloat16)

        output_atom = fx.make_copy_atom(fx.UniversalCopy(store_bits), fx.BFloat16)
        _copy_lane(
            output_atom,
            output_register,
            output_destination,
            weights_per_lane,
            store_bits // 16,
        )


@flyc.jit
def _launch_dequantize_scale_group(
    packed,
    scales,
    tensor_scale,
    out,
    n: fx.Constexpr,
    k: fx.Constexpr,
    weights_per_lane: fx.Constexpr,
    block_threads: fx.Constexpr,
    packed_bits: fx.Constexpr,
    store_bits: fx.Constexpr,
    scale_is_divisor: fx.Constexpr,
    stream: fx.Stream,
):
    assert k > 0 and k % GROUP_K == 0, "NVFP4 requires complete K16 groups"
    blocks_k = fx.ceildiv(k, block_threads * weights_per_lane).value
    _dequantize_scale_group(
        packed,
        scales,
        tensor_scale,
        out,
        n,
        k,
        weights_per_lane,
        block_threads,
        packed_bits,
        store_bits,
        scale_is_divisor,
    ).launch(
        grid=(n * blocks_k, 1, 1),
        block=(block_threads, 1, 1),
        stream=stream,
    )


def dequantize_scale_group(
    packed,
    scales,
    tensor_scale,
    k,
    *,
    config=None,
    weights_per_lane=None,
    out=None,
    scale_is_divisor=False,
):
    """Decode checkpoint rows to BF16. A checkpoint divisor can be passed directly."""
    if type(k) is not int or k <= 0 or k % GROUP_K:
        raise ValueError("K must be a positive multiple of 16")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    for name, tensor, dtype, rank in (
        ("packed", packed, torch.uint8, 2),
        ("scales", scales, torch.uint8, 2),
        ("tensor_scale", tensor_scale, torch.float32, 1),
        ("out", out, torch.bfloat16, 2),
    ):
        if name == "out" and tensor is None:
            continue
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise TypeError(f"{name} must be a {dtype} tensor")
        if (
            tensor.ndim != rank
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError(f"{name} must be a contiguous rank-{rank} GPU tensor")
        if tensor.device != packed.device:
            raise ValueError("All tensors must be on the same GPU")
        if torch.is_grad_enabled() and tensor.requires_grad:
            raise RuntimeError("NVFP4 dequantization does not support autograd")
    n = packed.shape[0]
    packed_k = k // 2
    if n <= 0 or packed.shape != (n, packed_k) or scales.shape != (n, k // GROUP_K):
        raise ValueError("Packed weights and scales must match the logical (N, K)")
    if tensor_scale.shape != (1,):
        raise ValueError("tensor_scale must contain one FP32 value")
    if weights_per_lane is not None and config is not None:
        raise ValueError("Pass either config or weights_per_lane")
    if weights_per_lane is not None:
        config = Config(weights_per_lane=weights_per_lane, block_threads=32)
    if config is None:
        arch = torch.cuda.get_device_properties(packed.device).gcnArchName.split(":")[0]
        config = (
            GFX1151_CONFIGS.get((n, k), Config()) if arch == "gfx1151" else Config()
        )
    if not isinstance(config, Config):
        raise TypeError("config must be a Config")
    if config.weights_per_lane not in (8, 16) or config.block_threads not in (
        32,
        64,
        128,
        256,
    ):
        raise ValueError("Choose 8 or 16 weights per lane and 32 to 256 block threads")
    if out is not None:
        if out.shape != (n, k):
            raise ValueError("out must have shape (N, K)")
        start = out.data_ptr()
        end = start + out.numel() * out.element_size()
        for source in (packed, scales, tensor_scale):
            source_start = source.data_ptr()
            source_end = source_start + source.numel() * source.element_size()
            if start < source_end and source_start < end:
                raise ValueError("out must not overlap any input")

    with torch.cuda.device(packed.device):
        supplied_out = out is not None
        if out is None:
            out = torch.empty((n, k), dtype=torch.bfloat16, device=packed.device)
        weights_per_lane = config.weights_per_lane
        packed_bits = 8 * math.gcd(weights_per_lane // 2, packed.data_ptr())
        store_bits = 16 * math.gcd(WORD_K, out.data_ptr() // out.element_size())
        _launch_dequantize_scale_group(
            packed,
            scales,
            tensor_scale,
            out,
            n,
            k,
            weights_per_lane,
            config.block_threads,
            packed_bits,
            store_bits,
            scale_is_divisor,
            fx.Stream(torch.cuda.current_stream()),
        )
        if supplied_out:
            torch.autograd.graph.increment_version(out)
    return out


def matmul_nvfp4_unfused(
    a, packed, scales, tensor_scale, *, out=None, workspace=None, scale_is_divisor=False
):
    """Return A @ W.T using the tuned decoder to fill a dense BF16 W."""
    if (
        not isinstance(a, torch.Tensor)
        or not a.is_cuda
        or a.dtype != torch.bfloat16
        or a.ndim != 2
        or not a.is_contiguous()
        or a.is_neg()
    ):
        raise ValueError("A must be a contiguous BF16 matrix on a ROCm GPU")
    m, k = a.shape
    if m <= 0 or k <= 0 or k % 16:
        raise ValueError("A must have positive dimensions and K divisible by 16")
    if (
        not isinstance(packed, torch.Tensor)
        or packed.ndim != 2
        or packed.device != a.device
        or packed.shape[0] == 0
        or packed.shape[1] != k // 2
    ):
        raise ValueError("Packed weights must have shape (N,K/2) on A's device")
    n = packed.shape[0]
    if not isinstance(scales, torch.Tensor) or scales.dtype not in (
        torch.uint8,
        torch.float8_e4m3fn,
    ):
        raise TypeError("Scales must contain E4M3FN bytes")
    if not isinstance(tensor_scale, torch.Tensor) or tensor_scale.shape not in (
        (),
        (1,),
    ):
        raise ValueError("Tensor scale must be a scalar or length-one tensor")
    if torch.is_grad_enabled() and a.requires_grad:
        raise RuntimeError("matmul_nvfp4_unfused does not support autograd")

    destinations = ((out, (m, n), "out"), (workspace, (n, k), "workspace"))
    for tensor, shape, name in destinations:
        if tensor is None:
            continue
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != a.device
            or tensor.dtype != torch.bfloat16
            or tensor.shape != shape
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError(
                f"{name} must be contiguous BF16 with shape {shape} on A's device"
            )
        if torch.is_grad_enabled() and tensor.requires_grad:
            raise RuntimeError("matmul_nvfp4_unfused does not support autograd")
    # The decoder can overwrite workspace and the GEMM can overwrite out.
    for dest, sources in (
        (out, (a, packed, scales, tensor_scale, workspace)),
        (workspace, (a,)),
    ):
        if dest is None:
            continue
        start = dest.data_ptr()
        stop = start + dest.numel() * dest.element_size()
        for source in sources:
            if source is None or source.device != a.device:
                continue
            source_start = source.data_ptr()
            source_stop = source_start + source.numel() * source.element_size()
            if start < source_stop and source_start < stop:
                raise ValueError(
                    "Output and workspace must not overlap inputs or each other"
                )

    w = dequantize_scale_group(  # noqa: F841 -- consumed by TODO 1
        packed,
        scales.view(torch.uint8),
        tensor_scale.reshape(1),
        k,
        out=workspace,
        scale_is_divisor=scale_is_divisor,
    )
    # TODO 1. Present W with the contracting K axis first.
    right_operand = None
    if right_operand is None:
        raise NotImplementedError("Fill in right_operand.")
    return torch.mm(a, right_operand, out=out)


def solve():
    # Trace a unit activation at K=16 and a sum over K=15,16.
    a = torch.zeros((2, 32), dtype=torch.bfloat16, device="cuda")
    a[0, 16] = 1
    a[1, 15:17] = 1
    packed = torch.tensor([[0x22] * 16] * 2, dtype=torch.uint8, device="cuda")
    scales = torch.tensor(
        [[0x38, 0x3C], [0x38, 0x38]], dtype=torch.uint8, device="cuda"
    )
    divisor = torch.tensor(2.0, device="cuda")
    w = torch.empty((2, 32), dtype=torch.bfloat16, device="cuda")
    c = torch.empty((2, 2), dtype=torch.bfloat16, device="cuda")
    assert (
        matmul_nvfp4_unfused(
            a, packed, scales, divisor, out=c, workspace=w, scale_is_divisor=True
        )
        is c
    )
    torch.testing.assert_close(
        c.cpu(), torch.tensor([[0.75, 0.5], [1.25, 1.0]], dtype=torch.bfloat16)
    )
    torch.testing.assert_close(
        w.cpu(),
        torch.tensor([[0.5] * 16 + [0.75] * 16, [0.5] * 32], dtype=torch.bfloat16),
    )
    torch.testing.assert_close(
        matmul_nvfp4_unfused(a, packed, scales, divisor.reciprocal()), c
    )
    return "C[0, 0] = 0.75, C[1, 0] = 1.25."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
