"""Decode checkpoint-native NVFP4 weights, then multiply in BF16."""

import importlib.util
import sys
from pathlib import Path

import torch

_DECODER_PATH = (
    Path(__file__).resolve().parents[1] / "01-nvfp4-format/06-tune-dequant/solution.py"
)
_decoder_spec = importlib.util.spec_from_file_location(
    "_nvfp4_tuned_decoder", _DECODER_PATH
)
if _decoder_spec is None or _decoder_spec.loader is None:
    raise ImportError(f"Cannot load the NVFP4 decoder at {_DECODER_PATH}")
_decoder = importlib.util.module_from_spec(_decoder_spec)
sys.modules[_decoder_spec.name] = _decoder
_decoder_spec.loader.exec_module(_decoder)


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

    w = _decoder.dequantize_tuned(  # noqa: F841 -- consumed by TODO 1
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
