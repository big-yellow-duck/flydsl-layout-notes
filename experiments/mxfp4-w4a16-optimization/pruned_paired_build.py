"""Prebuild the lesson launch bridges using the metadata of their GPU tensors."""

from __future__ import annotations

import os
import runpy
from functools import lru_cache
from pathlib import Path
from typing import Any

_LESSONS = (3, 4, 5)
_PACKS = (64, 128)


_EXPERIMENT = Path(__file__).resolve().parent

LESSON_PATHS = {
    4: _EXPERIMENT / "channel_packed_baseline.py",
    5: _EXPERIMENT / "paired-k-b-staging/solution.py",
}


@lru_cache(maxsize=2)
def load_lesson(lesson_id):
    return runpy.run_path(str(LESSON_PATHS[lesson_id]))


@lru_cache(maxsize=2)
def _load_checkpoint_kernel(path):
    return runpy.run_path(str(path))


def prebuild(
    lesson_id: int,
    shape: tuple[int, int, int],
    pack_channels: int,
    config_dict: dict[str, Any],
    *,
    checkpoint_kernel: Path | None = None,
    fenced_decode_boundaries: tuple[int, ...] = (),
) -> dict[str, Any]:
    """Compile one specialization into the inherited FlyDSL disk cache.

    The caller should set ``FLYDSL_RUNTIME_CACHE_DIR`` and
    ``FLYDSL_GPU_ARCH`` before submitting this function.  The function sets
    ``COMPILE_ONLY=1`` locally and returns a small serializable status record;
    it never creates a CUDA device or launches a GPU kernel.
    """
    if (
        lesson_id not in _LESSONS
        or (lesson_id == 3 and checkpoint_kernel is None)
        or (lesson_id == 4 and checkpoint_kernel is not None)
    ):
        raise ValueError(
            f"Unsupported lesson or checkpoint kernel: {lesson_id}, {checkpoint_kernel}"
        )
    if pack_channels not in _PACKS:
        raise ValueError(f"pack_channels must be 64 or 128, got {pack_channels!r}")
    if len(shape) != 3 or any(type(x) is not int or x <= 0 for x in shape):
        raise ValueError(f"shape must be a positive integer (M, N, K), got {shape!r}")

    # Imports happen after validation so a malformed queue item does not load
    # LLVM in the parent process.  FLYDSL_GPU_ARCH permits this on CPU hosts.
    import torch
    from flydsl import expr as fx
    from flydsl.compiler.diagnostics import DSLCompileError
    from flydsl.compiler.external_llvm import ExternalLLVMError

    lesson = (
        _load_checkpoint_kernel(checkpoint_kernel)
        if checkpoint_kernel
        else load_lesson(lesson_id)
    )
    config = lesson["Config"](**config_dict)
    m, n, k = shape
    meta = torch.device("meta")
    a = torch.empty((m, k), dtype=torch.bfloat16, device=meta)
    if checkpoint_kernel:
        packed = torch.empty((n, k // 2), dtype=torch.uint8, device=meta)
        scales = torch.empty((n, k // 32), dtype=torch.uint8, device=meta)
    elif lesson_id == 4:
        padded_n = n + (-n) % 8
        packed = torch.empty((k, padded_n // 2), dtype=torch.uint8, device=meta)
        scales = torch.empty((k // 32, padded_n), dtype=torch.uint8, device=meta)
    else:
        tiles = (n + pack_channels - 1) // pack_channels
        lanes, pairs = (32, 4) if pack_channels == 64 else (128, 2)
        packed = torch.empty(
            (k // 32, tiles, pairs, lanes, 8), dtype=torch.uint8, device=meta
        )
        scales = torch.empty(
            (k // 32, tiles * pack_channels), dtype=torch.uint8, device=meta
        )
    out = torch.empty((m, n), dtype=torch.bfloat16, device=meta)
    partials, counters = fx.Empty(), fx.Empty()
    if config.split_k > 1:
        block_m = config.group_tile_m * config.wave_groups_m
        block_n = config.group_tile_n * config.wave_groups_n
        tiles = ((m + block_m - 1) // block_m) * ((n + block_n - 1) // block_n)
        tiles *= config.wave_groups_m * config.wave_groups_n
        partials = torch.empty(
            tiles * config.split_k * config.group_tile_m * config.group_tile_n,
            dtype=torch.float32,
            device=meta,
        )
        counters = torch.empty(
            tiles * config.compute_threads, dtype=torch.int32, device=meta
        )

    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    os.environ.setdefault("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    os.environ.setdefault("FLYDSL_RUNTIME_RUN_ONLY", "0")
    try:
        bridge_name = {
            3: "_launch_matmul_mxfp4_w4a16",
            4: "_launch_matmul_mxfp4_channel_packed",
            5: "_launch_matmul_mxfp4_paired_k",
        }[lesson_id]
        bridge = (
            lesson[bridge_name]
            if bridge_name in lesson
            else getattr(lesson["_fused"], bridge_name)
        )
        kwargs = {
            "GROUP_TILE_M": config.group_tile_m,
            "GROUP_TILE_N": config.group_tile_n,
            "STAGE_K": config.stage_k,
            "WAVES_M": config.waves_per_group_m,
            "WAVES_N": config.waves_per_group_n,
            "WAVE_GROUPS_M": config.wave_groups_m,
            "WAVE_GROUPS_N": config.wave_groups_n,
            "K_UNROLL": config.k_unroll,
            "RIGHT_CACHE_MODIFIER": config.right_cache_modifier,
            "LEFT_CACHE_MODIFIER": config.left_cache_modifier,
            "LEFT_IN_REGISTERS": config.left_in_registers,
            "GROUP_M": config.traversal_group_m,
            "SPLIT_K": config.split_k,
        }
        if lesson_id in (3, 4):
            kwargs["RIGHT_IN_REGISTERS"] = config.right_in_registers
            if hasattr(config, "_lds_plan"):
                kwargs["LDS_PLAN"] = config._lds_plan
        else:
            kwargs.update(
                PACK_CHANNELS=pack_channels,
                MIDPOINT_BOUNDARY=config.midpoint_boundary,
                B_LDS_PADDING=config.b_lds_padding,
            )
        if fenced_decode_boundaries:
            kwargs.update(
                DECODE_WORD_BOUNDARIES=fenced_decode_boundaries, FENCE_DECODES=True
            )
        bridge(
            a,
            packed,
            scales,
            out,
            partials,
            counters,
            *shape,
            stream=fx.Stream(0),
            **kwargs,
        )
    except (DSLCompileError, ExternalLLVMError) as error:
        return {
            "ok": False,
            "lesson_id": lesson_id,
            "shape": shape,
            "pack_channels": pack_channels,
            "error": f"{type(error).__name__}: {error}",
        }
    finally:
        if old is None:
            os.environ.pop("COMPILE_ONLY", None)
        else:
            os.environ["COMPILE_ONLY"] = old
    bridge._mem_cache.clear()
    bridge._last_compiled = None
    if bridge.cache_manager:
        bridge.cache_manager.memory_cache.clear()
    return {
        "ok": True,
        "lesson_id": lesson_id,
        "shape": shape,
        "pack_channels": pack_channels,
        "config": config_dict,
    }
