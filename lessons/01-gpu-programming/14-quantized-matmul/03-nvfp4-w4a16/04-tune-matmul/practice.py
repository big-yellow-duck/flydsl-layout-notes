"""Select the NVFP4 matmul schedule for the two measured Qwen projections."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import torch


def _load_lesson(directory):
    path = Path(__file__).resolve().parents[1] / directory / "solution.py"
    name = "_nvfp4_" + directory.replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_fused = _load_lesson("03-fused-dequant-matmul")
_unfused = _load_lesson("02-dequant-matmul")

DOWN = (5120, 17408)
GATE = (17408, 5120)

_SMALL = _fused.Config(
    group_tile_n=128, stage_k=64, waves_per_group_n=4, split_k=2, k_unroll=2
)
_MEDIUM = replace(
    _SMALL, group_tile_m=128, split_k=1, k_unroll=1, left_in_registers=False
)
_LARGE = replace(_MEDIUM, group_tile_m=256, stage_k=32, waves_per_group_m=2)
_DOWN_M64 = _fused.Config(
    group_tile_m=64,
    stage_k=32,
    waves_per_group_m=2,
    waves_per_group_n=1,
    split_k=2,
    k_unroll=2,
)
_GATE_M64 = replace(_DOWN_M64, split_k=4)
_FUSED_CONFIGS = {
    DOWN: {
        16: _SMALL,
        32: _DOWN_M64,
        64: _DOWN_M64,
        128: _MEDIUM,
        256: replace(_LARGE, stage_k=64),
        512: _LARGE,
    },
    GATE: {
        16: _SMALL,
        32: replace(_GATE_M64, group_tile_m=32),
        64: _GATE_M64,
        128: _MEDIUM,
        256: _LARGE,
    },
}


def select_config(shape):
    """Return the fused config for (M,N,K), or None for the unfused path."""
    m, n, k = shape
    configs = _FUSED_CONFIGS.get((n, k))
    if m < 1 or configs is None:
        raise ValueError("Use a positive M and one of the two Qwen projection shapes")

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


def matmul_nvfp4_tiled(
    a,
    b_packed,
    b_scales,
    b_tensor_scale,
    *,
    out=None,
    workspace=None,
    scale_is_divisor=False,
):
    """Apply the measured dispatch policy to checkpoint-native Qwen weights."""
    if not isinstance(a, torch.Tensor) or a.ndim != 2:
        raise ValueError("A must be a two-dimensional tensor")
    if not isinstance(b_packed, torch.Tensor) or b_packed.ndim != 2:
        raise ValueError("Packed weights must be a checkpoint matrix (N,K/2)")
    m, k = a.shape
    n = b_packed.shape[0]
    config = select_config((m, n, k))
    args = (a, b_packed, b_scales, b_tensor_scale)
    if config is None:
        return _unfused.matmul_nvfp4_unfused(
            *args, out=out, workspace=workspace, scale_is_divisor=scale_is_divisor
        )
    return _fused.matmul_nvfp4_w4a16(
        *args, out=out, config=config, scale_is_divisor=scale_is_divisor
    )


def solve():
    assert select_config((16, *DOWN)) == _SMALL
    assert select_config((17, *DOWN)) == _DOWN_M64
    assert select_config((128, *DOWN)) == _MEDIUM
    assert select_config((256, *GATE)) == _LARGE
    assert select_config((257, *GATE)) is None
    assert select_config((512, *DOWN)) == _LARGE
    assert select_config((513, *DOWN)) is None

    for m, (n, k) in ((128, DOWN), (512, GATE)):
        a = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
        a[:, 16] = 1
        a[64:, 15] = 1
        b_packed = torch.full((n, k // 2), 0x22, dtype=torch.uint8, device="cuda")
        b_scales = torch.full((n, k // 16), 0x38, dtype=torch.uint8, device="cuda")
        b_scales[::2, 1] = 0x3C
        divisor = torch.tensor(2.0, device="cuda")
        storage = torch.full((m * n + 16,), -99, dtype=torch.bfloat16, device="cuda")
        c = storage[:-16].view(m, n)

        assert (
            matmul_nvfp4_tiled(
                a, b_packed, b_scales, divisor, out=c, scale_is_divisor=True
            )
            is c
        )
        torch.cuda.synchronize()

        expected = torch.full((m, n), 0.5, dtype=torch.bfloat16, device="cuda")
        expected[:, ::2] = 0.75
        expected[64:] += 0.5
        torch.testing.assert_close(c, expected, rtol=0, atol=0)
        assert (storage[-16:] == -99).all().item()

    return (
        "Down uses fused at M=128, gate uses unfused at M=512. C[0,0] = 0.75 in both."
    )


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from error
