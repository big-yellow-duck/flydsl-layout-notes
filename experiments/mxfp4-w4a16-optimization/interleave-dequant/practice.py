"""Schedule next-stage MXFP4 decode across the current stage's WMMA steps."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import torch


def _load_fused():
    path = (
        Path(__file__).resolve().parents[3]
        / "lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16/03-fused-dequant-matmul/solution.py"
    )
    spec = importlib.util.spec_from_file_location("_mxfp4_interleave_fused", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_fused = _load_fused()
_TRACE_CONFIG = _fused.Config(
    group_tile_m=32,
    group_tile_n=64,
    stage_k=32,
    waves_per_group_n=4,
    split_k=1,
    k_unroll=1,
    left_in_registers=False,
)


def _decode_word_boundaries(config):
    wmma_steps = config.stage_k // 16  # noqa: F841 -- used by TODO 2
    # TODO 1. Fill in words_per_lane. See the lesson README.
    words_per_lane = None
    if words_per_lane is None:
        raise NotImplementedError("Fill in words_per_lane.")
    # TODO 2. Fill in word_boundaries. See the lesson README.
    word_boundaries = None
    if word_boundaries is None:
        raise NotImplementedError("Fill in word_boundaries.")
    return word_boundaries


def matmul_mxfp4_interleaved(a, b_packed, b_scales, *, out=None, config=None):
    """Interleave next-stage B decode with BF16 WMMA, with B through LDS."""
    if config is None:
        config = _TRACE_CONFIG
    _fused.validate_config(config)
    return _fused.matmul_mxfp4_w4a16(
        a,
        b_packed,
        b_scales,
        out=out,
        config=config,
        decode_word_boundaries=_decode_word_boundaries(config),
        fence_decodes=True,
    )


def solve():
    assert _decode_word_boundaries(_TRACE_CONFIG) == (0, 1, 2)
    one_word = replace(
        _TRACE_CONFIG, group_tile_n=16, waves_per_group_m=2, waves_per_group_n=1
    )
    assert _decode_word_boundaries(one_word) == (0, 0, 1)

    m, n, k = 33, 65, 96
    a = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
    a[:, 0] = 1
    a[:, 32] = 1
    a[16:, 48] = 1
    a[32:, 64] = 1
    b_packed = torch.full((n, k // 2), 0x22, dtype=torch.uint8, device="cuda")
    b_scales = torch.full((n, k // 32), 127, dtype=torch.uint8, device="cuda")
    b_scales[:, 0] = 126
    b_scales[::2, 1] = 128
    b_scales[:, 2] = 129

    expected = torch.full((m, n), 1.5, dtype=torch.bfloat16, device="cuda")
    expected[:, ::2] = 2.5
    expected[16:, 1::2] += 1
    expected[16:, ::2] += 2
    expected[32:] += 4
    storage = torch.full((m * n + 16,), -99, dtype=torch.bfloat16, device="cuda")
    c = storage[:-16].view(m, n)
    for launch in (_fused.matmul_mxfp4_w4a16, matmul_mxfp4_interleaved):
        c.fill_(float("nan"))
        assert launch(a, b_packed, b_scales, out=c, config=_TRACE_CONFIG) is c
        torch.cuda.synchronize()
        torch.testing.assert_close(c, expected, rtol=0, atol=0)
        assert (storage[-16:] == -99).all().item()

    return "Lane 0 decodes slots 0 and 1 in separate steps. C[0,0] = 2.5 and C[32,0] = 8.5."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from error
