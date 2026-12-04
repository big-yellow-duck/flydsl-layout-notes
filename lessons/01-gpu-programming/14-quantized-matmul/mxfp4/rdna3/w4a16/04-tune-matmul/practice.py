"""Select an MXFP4 matmul schedule for two measured Quark projections."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import torch


def _load_lesson(directory):
    path = Path(__file__).resolve().parents[1] / directory / "solution.py"
    name = "_mxfp4_" + directory.replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_fused = _load_lesson("03-fused-dequant-matmul")
_unfused = _load_lesson("02-dequant-matmul")

DOWN = (5120, 17408)
GATE_UP = (34816, 5120)

_DOWN_16 = _fused.Config(
    group_tile_n=64,
    stage_k=64,
    waves_per_group_n=4,
    split_k=2,
    k_unroll=2,
    left_cache_modifier=2,
)
_M32 = replace(
    _DOWN_16,
    group_tile_m=32,
    k_unroll=1,
    right_cache_modifier=0,
    left_cache_modifier=0,
)
_DOWN_64 = _fused.Config(
    group_tile_m=64,
    group_tile_n=32,
    stage_k=32,
    waves_per_group_n=1,
    wave_groups_n=2,
    split_k=1,
    k_unroll=4,
    right_cache_modifier=0,
)
_GATE_UP_16 = replace(_DOWN_16, group_tile_n=128, left_cache_modifier=0)
_GATE_UP_64 = replace(_M32, group_tile_m=64, waves_per_group_n=2, k_unroll=2)
_GATE_UP_128 = replace(
    _GATE_UP_16,
    group_tile_m=128,
    split_k=1,
    k_unroll=1,
    left_in_registers=False,
)
_DOWN_128 = replace(
    _GATE_UP_128,
    stage_k=32,
    right_cache_modifier=0,
    left_cache_modifier=2,
)
_LARGE = replace(_GATE_UP_128, group_tile_m=256, stage_k=32, waves_per_group_m=2)
_FUSED_CONFIGS = {
    DOWN: {
        16: _DOWN_16,
        32: _M32,
        64: _DOWN_64,
        128: _DOWN_128,
        256: _LARGE,
        512: _LARGE,
    },
    GATE_UP: {
        16: _GATE_UP_16,
        32: _M32,
        64: _GATE_UP_64,
        128: _GATE_UP_128,
        256: _LARGE,
        512: _LARGE,
    },
}


def select_config(shape):
    """Return a fused configuration for (M,N,K), or None for two launches."""
    m, n, k = shape
    configs = _FUSED_CONFIGS.get((n, k))
    if m < 1 or configs is None:
        raise ValueError("Use a positive M and one of the two Quark projection shapes")

    # TODO 1. Fill in fused_m_limit. See the lesson README.
    fused_m_limit = None
    if fused_m_limit is None:
        raise NotImplementedError("Fill in fused_m_limit.")
    if m > fused_m_limit:
        return None

    # TODO 2. Fill in m_bucket. See the lesson README.
    m_bucket = None
    if m_bucket is None:
        raise NotImplementedError("Fill in m_bucket.")
    return configs[m_bucket]


def matmul_mxfp4_tuned(a, b_packed, b_scales, *, out=None):
    """Multiply BF16 A by checkpoint-native MXFP4 B with the measured schedules."""
    inputs = (
        ("a", a, torch.bfloat16),
        ("b_packed", b_packed, torch.uint8),
        ("b_scales", b_scales, torch.uint8),
    )
    for name, tensor, dtype in inputs:
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise TypeError(f"{name} must be a {dtype} tensor")
        if (
            tensor.ndim != 2
            or tensor.layout != torch.strided
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError(f"{name} must be a contiguous two-dimensional GPU tensor")
        if tensor.device != a.device:
            raise ValueError("All inputs must be on the same device")

    m, k = a.shape
    n = b_packed.shape[0]
    config = select_config((m, n, k))
    if config is not None:
        return _fused.matmul_mxfp4_w4a16(a, b_packed, b_scales, out=out, config=config)

    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    arch = torch.cuda.get_device_properties(a.device).gcnArchName.split(":")[0]
    if arch not in ("gfx1151", "gfx1152"):
        raise RuntimeError(f"This lesson requires gfx1151/gfx1152; detected {arch}")
    if torch.is_grad_enabled() and a.requires_grad:
        raise RuntimeError("matmul_mxfp4_tuned does not support autograd")
    if out is not None:
        if (
            not isinstance(out, torch.Tensor)
            or out.shape != (m, n)
            or out.dtype != a.dtype
            or out.device != a.device
            or out.layout != torch.strided
            or not out.is_contiguous()
            or out.is_neg()
        ):
            raise ValueError("out must be a contiguous BF16 (M,N) matrix on A's device")
        if torch.is_grad_enabled() and out.requires_grad:
            raise RuntimeError("matmul_mxfp4_tuned does not support autograd")
        start = out.data_ptr()
        stop = start + out.numel() * out.element_size()
        for name, tensor, _ in inputs:
            tensor_start = tensor.data_ptr()
            tensor_stop = tensor_start + tensor.numel() * tensor.element_size()
            if start < tensor_stop and tensor_start < stop:
                raise ValueError(f"out must not overlap {name}")

    b = _unfused.dequantize_mxfp4(b_packed, b_scales, k)
    return torch.mm(a, b.T, out=out)


def solve():
    assert select_config((1, *DOWN)) == _DOWN_16
    assert select_config((16, *DOWN)) == _DOWN_16
    assert select_config((17, *DOWN)) == _M32
    assert select_config((33, *DOWN)) == _DOWN_64
    assert select_config((128, *DOWN)) == _DOWN_128
    assert select_config((128, *GATE_UP)) == _GATE_UP_128
    for projection in (DOWN, GATE_UP):
        assert select_config((129, *projection)) == _LARGE
        assert select_config((512, *projection)) == _LARGE
        assert select_config((513, *projection)) is None

    for m, (n, k) in ((512, DOWN), (513, GATE_UP)):
        a = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
        a[:, 32] = 1
        a[256:, 31] = 1
        b_packed = torch.full((n, k // 2), 0x22, dtype=torch.uint8, device="cuda")
        b_scales = torch.full((n, k // 32), 127, dtype=torch.uint8, device="cuda")
        b_scales[:, 0] = 126
        b_scales[::2, 1] = 128

        storage = torch.full((m * n + 16,), -99, dtype=torch.bfloat16, device="cuda")
        c = storage[:-16].view(m, n)
        assert matmul_mxfp4_tuned(a, b_packed, b_scales, out=c) is c
        torch.cuda.synchronize()

        expected = torch.ones_like(c)
        expected[:, ::2] = 2
        expected[256:] += 0.5
        torch.testing.assert_close(c, expected, rtol=0, atol=0)
        assert (storage[-16:] == -99).all().item()

    return (
        "Down uses fused at M=512 and gate/up uses two launches at M=513. "
        "C[0,0] = 2.0 and C[256,0] = 2.5 in both."
    )


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from error
