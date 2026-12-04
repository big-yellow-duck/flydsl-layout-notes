"""Decode one vector of E4M3FN bytes with one E8M0 scale per 32 values."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

MX_BLOCK_K = 32


@flyc.kernel
def _dequantize_mxfp8_vector(
    codes: fx.Tensor, scales: fx.Tensor, out: fx.Tensor, k: fx.Constexpr
):
    codes_global_view = fx.rocdl.make_buffer_tensor(codes, num_records_bytes=k)
    scales_global_view = fx.rocdl.make_buffer_tensor(
        scales, num_records_bytes=fx.ceildiv(k, MX_BLOCK_K).value
    )
    out_global_view = fx.rocdl.make_buffer_tensor(out, num_records_bytes=2 * k)

    # TODO 1. Fill in group. See the lesson README.
    group = None
    if group is None:
        raise NotImplementedError("Fill in group.")
    lane = fx.thread_idx.x
    index = group * MX_BLOCK_K + lane
    if index < k:
        single = fx.make_layout(1, 1)
        code_source = fx.make_view(fx.get_iter(codes_global_view) + index, single)
        scale_source = fx.make_view(fx.get_iter(scales_global_view) + group, single)
        output_destination = fx.make_view(fx.get_iter(out_global_view) + index, single)
        code_register = fx.make_fragment_like(code_source)
        scale_register = fx.make_fragment_like(scale_source)
        output_register = fx.make_fragment_like(output_destination)
        load_byte = fx.make_copy_atom(fx.rocdl.BufferCopy8b(), fx.Uint8)
        store_bf16 = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        fx.copy(load_byte, code_source, code_register)
        fx.copy(load_byte, scale_source, scale_register)

        code = fx.Uint8(code_register[0]).to(fx.Int32)
        scale_byte = fx.Uint8(scale_register[0]).to(fx.Int32)
        # TODO 2. Fill in exponent. See the lesson README.
        exponent = None
        if exponent is None:
            raise NotImplementedError("Fill in exponent.")
        mantissa = (code & 7).to(fx.Float32)
        normal = (1.0 + mantissa * 0.125) * fx.exp2(exponent.to(fx.Float32) - 7.0)
        # TODO 3. Fill in subnormal. See the lesson README.
        subnormal = None
        if subnormal is None:
            raise NotImplementedError("Fill in subnormal.")
        magnitude = (exponent == 0).select(subnormal, normal)
        value = ((code & 128) != 0).select(-magnitude, magnitude)
        # E8M0 byte zero represents 2^-127, which is subnormal in FP32.
        scale_bits = (scale_byte == 0).select(0x00400000, scale_byte << 23)
        scaled = value * scale_bits.bitcast(fx.Float32)
        is_nan = ((code & 127) == 127) | (scale_byte == 255)
        output_register[0] = is_nan.select(fx.Float32(float("nan")), scaled).to(
            fx.BFloat16
        )
        fx.copy(store_bf16, output_register, output_destination)


@flyc.jit
def _launch_dequantize_mxfp8_vector(
    codes: fx.Tensor,
    scales: fx.Tensor,
    out: fx.Tensor,
    k: fx.Constexpr,
    stream: fx.Stream,
):
    _dequantize_mxfp8_vector(codes, scales, out, k).launch(
        grid=(fx.ceildiv(k, MX_BLOCK_K), 1, 1), block=(MX_BLOCK_K, 1, 1), stream=stream
    )


def dequantize_mxfp8_vector(codes, scales, *, out=None):
    """Expand a contiguous ROCm vector of byte codes to BF16."""
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    for name, tensor, dtype in (
        ("codes", codes, torch.uint8),
        ("scales", scales, torch.uint8),
        ("out", out, torch.bfloat16),
    ):
        if name == "out" and tensor is None:
            continue
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise TypeError(f"{name} must be a {dtype} tensor")
        if (
            not tensor.is_cuda
            or tensor.layout != torch.strided
            or tensor.ndim != 1
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError(f"{name} must be a contiguous ROCm GPU vector")
        if tensor.device != codes.device:
            raise ValueError(f"{name} must be on the codes device")
    k = codes.numel()
    if k == 0 or scales.shape != (math.ceil(k / MX_BLOCK_K),):
        raise ValueError("Expected K > 0 and one scale per 32 values")
    if out is not None:
        if out.shape != codes.shape:
            raise ValueError("out must match the codes shape")
        if torch.is_grad_enabled() and out.requires_grad:
            raise RuntimeError("dequantize_mxfp8_vector does not support autograd")
        start = out.data_ptr()
        for tensor in (codes, scales):
            address = tensor.data_ptr()
            if start < address + tensor.nbytes and address < start + out.nbytes:
                raise ValueError("out must not overlap codes or scales")
    with torch.cuda.device(codes.device):
        output = (
            out if out is not None else torch.empty_like(codes, dtype=torch.bfloat16)
        )
        _launch_dequantize_mxfp8_vector(
            codes, scales, output, k, fx.Stream(torch.cuda.current_stream(codes.device))
        )
        if out is not None:
            torch.autograd.graph.increment_version(out)
    return output


def solve():
    codes = torch.full((46,), 0x38, dtype=torch.uint8)
    codes[31], codes[32], codes[44] = 0x01, 0x81, 0x7E
    scales = torch.tensor([127, 119], dtype=torch.uint8)
    expected = (
        codes.view(torch.float8_e4m3fn).float()
        * torch.exp2(scales.float() - 127).repeat_interleave(MX_BLOCK_K)[:46]
    ).bfloat16()
    storage = torch.full((47,), -99, dtype=torch.bfloat16, device="cuda")
    out = storage[:46]
    assert dequantize_mxfp8_vector(codes.cuda(), scales.cuda(), out=out) is out
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    assert storage[-1].item() == -99
    return {"K": 46, "K=31,32,44": out[[31, 32, 44]].tolist()}


def main():
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None


if __name__ == "__main__":
    main()
