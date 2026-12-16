# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Stage-local LDS layouts for RDNA 4 FP8 WMMA with repacked NVFP4 weights."""

import ctypes as ct
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, scf

GROUP_K = 16
TILE_N, TILE_K = 64, 64


@dataclass(frozen=True)
class RepackedWeights:
    packed: torch.Tensor
    scales: torch.Tensor
    channels: int
    k: int
    multiplier: torch.Tensor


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
    """Prepare matching weight and scale panels. Apply the multiplier at output."""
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
    if packed.is_cuda and packed.data_ptr() % 8 == 0:
        shape = (cdiv(n, 64), cdiv(k, 64), 64)
        weights_out = packed.new_empty((*shape, 32))
        scales_out = scales.new_empty((*shape, 4))
        with torch.cuda.device(device):
            _launch_repack(
                packed,
                scales,
                weights_out,
                scales_out,
                n,
                k,
                fx.Stream(torch.cuda.current_stream()),
            )
        return RepackedWeights(weights_out, scales_out, n, k, multiplier.reshape(1))

    # Preserve CPU preparation and unaligned checkpoint views.
    words = packed.reshape(*packed.shape[:-1], -1, 4)
    b0, b1, b2, b3 = words.unbind(-1)
    first_byte = (b0 & 15) | (b2 << 4)
    second_byte = (b0 >> 4) | (b2 & 240)
    split_nibbles = torch.stack(
        (
            first_byte,
            second_byte,
            (b1 & 15) | (b3 << 4),
            (b1 >> 4) | (b3 & 240),
        ),
        dim=-1,
    ).reshape_as(packed)

    return RepackedWeights(
        _tile_groups(split_nibbles, TILE_K // 2),
        _tile_groups(scales, TILE_K // GROUP_K),
        n,
        k,
        multiplier.reshape(1),
    )


def cdiv(a, b):
    return -(a // -b)


NVFP4_GROUP_SIZE = GROUP_K


@dataclass(frozen=True)
class NvFp4GemmConfig:
    group_tile_m: int = 16
    group_tile_n: int = 64
    stage_k: int = 64
    waves_per_group_m: int = 1
    waves_per_group_n: int = 2
    traversal_group_m: int = 1
    split_k: int = 1
    wave_groups_m: int = 1
    wave_groups_n: int = 1
    k_unroll: int = 2
    right_cache_modifier: int = 0
    left_cache_modifier: int = 0
    left_in_registers: bool = True
    right_in_registers: bool = False
    lds_mode: str = "padding"
    workgroup_split_k: int = 1
    palette_in_lds: bool = False
    lds_buffers: int = 1

    @property
    def group_threads(self) -> int:
        return 32 * self.waves_per_group_m * self.waves_per_group_n

    @property
    def block_m(self) -> int:
        return self.group_tile_m * self.wave_groups_m

    @property
    def block_n(self) -> int:
        return self.group_tile_n * self.wave_groups_n


@dataclass(frozen=True)
class NvFp4RowSplitConfig:
    split_row: int
    bulk: NvFp4GemmConfig
    tail: NvFp4GemmConfig


def _split_k(
    config: NvFp4GemmConfig,
    m: int,
    n: int,
    k: int,
    target_blocks: int,
    max_split: int,
) -> NvFp4GemmConfig:
    blocks = cdiv(m, config.block_m) * cdiv(n, config.block_n)
    split = min(max_split, 1 << (cdiv(target_blocks, blocks) - 1).bit_length())
    while split > 1 and k < 2 * split * config.stage_k:
        split //= 2
    return replace(config, split_k=split)


@lru_cache(maxsize=512)
def select_config(
    m: int, n: int, k: int, num_cu: int, *, fp8_aligned: bool = False
) -> NvFp4GemmConfig | NvFp4RowSplitConfig | None:
    """Choose the WMMA schedule for the current projection."""
    if fp8_aligned:
        narrow_prefill = _select_narrow_prefill(m, n, k, num_cu)
        if narrow_prefill is not None:
            return narrow_prefill
        small_m = _select_small_m_config(m, n, k, num_cu)
        if small_m is not None:
            return small_m
        wide_tile_n = 0
        if (
            2048 <= m <= 3072
            and m % 256 == 0
            and 280 * num_cu <= n <= 308 * num_cu
            and n % 256 == 0
            and k == 4096
        ) or (
            4096 <= m <= 8192
            and m % 256 == 0
            and 224 * num_cu <= n <= 288 * num_cu
            and n % 256 == 0
            and 28672 <= k <= 34816
            and k % 1024 == 0
        ):
            wide_tile_n = 256
        elif (
            6144 <= m <= 8192
            and m % 128 == 0
            and 256 * num_cu <= n <= 336 * num_cu
            and n % 512 == 0
            and k in (4096, 6144)
        ):
            wide_tile_n = 512
        if wide_tile_n:
            # A wider column tile reuses the staged activations across more waves.
            return NvFp4GemmConfig(
                group_tile_m=128,
                group_tile_n=wide_tile_n,
                stage_k=32,
                waves_per_group_m=2,
                waves_per_group_n=wide_tile_n // 64,
                traversal_group_m=4,
                k_unroll=1,
                left_in_registers=False,
            )
        if (
            m >= 512
            and m % 256 == 0
            and n % 128 == 0
            and (
                192 * num_cu <= n <= 208 * num_cu
                and 12288 <= k <= 16384
                and k % 512 == 0
                or m >= 6144
                and 80 * num_cu <= n <= 104 * num_cu
                and k == 8192
            )
        ):
            cache_palette = k == 8192 and m <= 10240
            # At 512 rows the wider tile spills accumulators; one column wave
            # with a two-stage K unroll keeps the same weight reuse at lower cost.
            short_tile = m == 512
            return NvFp4GemmConfig(
                group_tile_m=128,
                group_tile_n=64 if short_tile else 128,
                stage_k=64,
                waves_per_group_m=4,
                waves_per_group_n=1 if short_tile else 2,
                traversal_group_m=4,
                k_unroll=4 if 512 < m <= 2048 or cache_palette else 2,
                left_in_registers=short_tile,
                palette_in_lds=cache_palette,
            )
    config = _select_gemm_config(m, n, k, num_cu, fp8_aligned=fp8_aligned)
    if (
        fp8_aligned
        and isinstance(config, NvFp4GemmConfig)
        and 112 <= m <= 128
        and 224 * num_cu <= n <= 288 * num_cu
        and n % 64 == 0
        and 2048 <= k <= 2560
        and k % 256 == 0
    ):
        return replace(config, palette_in_lds=True)
    return config


def _select_small_m_config(
    m: int, n: int, k: int, num_cu: int
) -> NvFp4GemmConfig | None:
    tiny = n <= 8 * num_cu
    short_projection = tiny and k <= 5632
    split_k_in_workgroup = (
        short_projection
        and n >= 2 * num_cu
        and k >= 4096
        and k % 256 == 0
        and (k % 512 == 0 or 4 * num_cu < n <= 7 * num_cu)
    )
    max_crossover_rows = 64 if split_k_in_workgroup else 32 if short_projection else 16
    if m > max_crossover_rows or k < 2048 or k % 64:
        return None
    if m > 1 and (n % 16 or k % 128):
        return None

    small_grid_deep_k = 128 * num_cu <= n < 192 * num_cu and k > 8192
    if tiny:
        max_dot_rows = 16 if short_projection else 8
        if split_k_in_workgroup:
            if k % 512:
                max_dot_rows = 20
            elif n > 6 * num_cu:
                # Three full four-row dot tiles can still beat the WMMA tail.
                max_dot_rows = 12 if m == 12 else 8
            elif k == 4096:
                if n < 3 * num_cu:
                    max_dot_rows = 28
                elif n < 4 * num_cu:
                    max_dot_rows = 20
            else:
                # Start with 32 dot rows for three WMMA column tiles. Each extra
                # column tile moves the switch four rows earlier.
                max_dot_rows = min(32, max(16, 32 - 4 * (n // 16 - 3)))
    elif n <= 16 * num_cu:
        max_dot_rows = 6
    elif n <= 32 * num_cu:
        max_dot_rows = 5 if n >= 19 * num_cu and 6656 <= k <= 6912 else 4
    elif small_grid_deep_k:
        max_dot_rows = 4
    elif (
        384 * num_cu <= n <= 640 * num_cu
        and 3072 <= k <= 4096
        or 384 * num_cu <= n <= 448 * num_cu
        and k >= 24576
    ):
        max_dot_rows = 2
    elif (
        k > 8192
        and k % 1024
        or 128 * num_cu <= n < 384 * num_cu
        and 3072 <= k <= 4096
        or 192 * num_cu <= n < 224 * num_cu
        and 12288 <= k <= 16384
    ):
        max_dot_rows = 3
    elif (
        n <= 128 * num_cu
        and k >= 8192
        or 704 * num_cu <= n < 1024 * num_cu
        and k == 3072
        or n >= 1024 * num_cu
        and k <= 4096
        or 672 * num_cu <= n < 768 * num_cu
        and 4608 <= k <= 5120
    ):
        max_dot_rows = 7
    else:
        max_dot_rows = 6
    if m > max_dot_rows:
        if split_k_in_workgroup:
            return NvFp4GemmConfig(
                group_tile_n=16,
                waves_per_group_n=1,
                workgroup_split_k=8,
                k_unroll=1,
                palette_in_lds=True,
            )
        return _select_crossover_wmma(m, n, k, num_cu)

    return None


def _select_narrow_prefill(
    m: int, n: int, k: int, num_cu: int
) -> NvFp4GemmConfig | None:
    if (
        28 * num_cu <= n <= 60 * num_cu
        and n % 16 == 0
        and 6144 <= k <= 7936
        and k % 256 == 0
    ):
        if k % 512 and n <= 48 * num_cu:
            # Dot tiles process a partial final K stage in this band.
            first_split_k_row = 3 if n >= 36 * num_cu else 5
        elif n <= 32 * num_cu:
            first_split_k_row = 17
        else:
            first_split_k_row = 6 if n <= 48 * num_cu or k % 512 else 7
        last_split_k_row = 144 if n <= 58 * num_cu else 96
        workgroup_split_k = 4
        if m > 64 and k == 7936 and n % 64 == 0:
            workgroup_split_k = 2
            last_split_k_row = 96 if 38 * num_cu <= n <= 42 * num_cu else 64
        if first_split_k_row <= m <= last_split_k_row:
            # Reduce equal K slices within each 16-column tile.
            return NvFp4GemmConfig(
                group_tile_m=32 if m >= 64 or m % 32 == 0 else 16,
                group_tile_n=16,
                waves_per_group_n=1,
                workgroup_split_k=workgroup_split_k,
                palette_in_lds=True,
            )
    if (
        96 <= m <= 144
        and m % 16 == 0
        and 4 * num_cu <= n <= 7 * num_cu
        and n % 16 == 0
        and 5120 <= k <= 6144
        and k % 512 == 0
    ):
        # Use one workgroup per tile and reduce its K slices in LDS.
        cache_palette = m <= 128 and n <= 5 * num_cu
        return NvFp4GemmConfig(
            group_tile_n=16,
            waves_per_group_n=1,
            workgroup_split_k=8,
            k_unroll=1 if cache_palette else 2,
            palette_in_lds=cache_palette,
        )
    if (
        384 <= m <= 768
        and m % 32 == 0
        and 4 * num_cu <= n <= 8 * num_cu
        and n % 16 == 0
        and 4608 <= k <= 5888
        and k % 256 == 0
        and (
            m >= 512 or k <= 5632 and (n <= 6 * num_cu or n <= 7 * num_cu and k == 4608)
        )
        and not (
            6 * num_cu < n <= 7 * num_cu and m <= 640 and m % 64 == 0 and k >= 5120
        )
    ):
        return NvFp4GemmConfig(
            group_tile_m=32,
            group_tile_n=16,
            waves_per_group_n=1,
            workgroup_split_k=4,
            k_unroll=1,
            palette_in_lds=True,
        )
    if (
        448 <= m <= 640
        and m % 64 == 0
        and 4 * num_cu <= n <= 7 * num_cu
        and n % 32 == 0
        and 5120 <= k <= 6144
        and k % 256 == 0
    ):
        # Reuse the palette across each short K split.
        shorter_m_tile = m == 512 or (m == 448 and n <= 5 * num_cu)
        return NvFp4GemmConfig(
            group_tile_m=32 if shorter_m_tile else 64,
            group_tile_n=32,
            waves_per_group_m=1 if shorter_m_tile else 2,
            waves_per_group_n=2 if shorter_m_tile else 1,
            split_k=4,
            palette_in_lds=True,
        )
    if (
        448 <= m <= 544
        and m % 32 == 0
        and 24 * num_cu <= n <= 32 * num_cu
        and n % 64 == 0
        and 6144 <= k <= 8192
        and k % 256 == 0
    ) or (
        112 <= m <= 128
        and 96 * num_cu <= n <= 112 * num_cu
        and n % 64 == 0
        and 8192 <= k <= 9216
        and k % 512 == 0
    ):
        # A taller M tile amortizes weight decode across more rows.
        return NvFp4GemmConfig(
            group_tile_m=128,
            group_tile_n=32,
            waves_per_group_m=4,
            waves_per_group_n=1,
            traversal_group_m=4,
            palette_in_lds=True,
        )
    return None


def _select_crossover_wmma(
    m: int, n: int, k: int, num_cu: int
) -> NvFp4GemmConfig | None:
    # A 128-K stage amortizes decode over the full WMMA row tile.
    if n <= 8 * num_cu and k <= 5632:
        if n < 4 * num_cu or (n < 6 * num_cu and k > 5120):
            return None
        config = NvFp4GemmConfig(
            group_tile_n=16,
            stage_k=128,
            waves_per_group_n=1,
        )
        return _split_k(config, m, n, k, 6 * num_cu, 8)
    if k < 4096 and k % 256:
        return NvFp4GemmConfig() if 448 * num_cu <= n <= 640 * num_cu else None
    if n < 16 * num_cu or (
        k > 16384 and not (384 * num_cu <= n <= 448 * num_cu and 24576 <= k <= 32768)
    ):
        return None
    narrow_tile = (
        n >= 1024 * num_cu
        and k <= 4096
        or 32 * num_cu < n <= 64 * num_cu
        and n % 32 == 16
        and 6144 <= k <= 8192
        or 192 * num_cu <= n < 224 * num_cu
        and k >= 12288
        or 672 * num_cu <= n < 768 * num_cu
        and 4608 <= k <= 5120
    )
    config = NvFp4GemmConfig(
        group_tile_n=16 if narrow_tile else 32,
        stage_k=128,
        waves_per_group_n=1 if narrow_tile else 2,
    )
    return _split_k(config, m, n, k, 6 * num_cu, 8 if n < 48 * num_cu else 2)


def _select_gemm_config(
    m: int, n: int, k: int, num_cu: int, *, fp8_aligned: bool = False
) -> NvFp4GemmConfig | NvFp4RowSplitConfig | None:
    if (m >= 1024 and n <= 24 * num_cu and k >= 4096) or (
        m >= 2048 and n <= 40 * num_cu and n % 128 == 64 and k >= 7168 and k % 1024 == 0
    ):
        # With few column tiles, tall prefill repeats the weight decode for
        # each row tile. A partial column tile adds padding to that work.
        return None

    if (
        512 <= m <= 640
        and 4 * num_cu <= n <= 6 * num_cu
        and n % 32 == 0
        and 5120 <= k <= 6144
        and k % 256 == 0
    ):
        # There are enough row tiles for a short split-K reduction to pay off.
        return NvFp4GemmConfig(
            group_tile_m=32,
            group_tile_n=32,
            stage_k=64,
            k_unroll=1,
            traversal_group_m=4,
            split_k=4,
            left_in_registers=False,
        )

    if m >= 512 and n <= 8 * num_cu and k >= 2048:
        # Narrow GEMMs cannot reuse much A across columns. At long M,
        # avoiding repeated decode and the split-K reduction pays off.
        return None

    if (
        m == 1
        and 16 * num_cu < n <= 128 * num_cu
        and k >= 4096
        and k % 128 == 0
        and n % 16 == 0
    ):
        # Stage whole scale groups cooperatively when each workgroup has
        # one output-channel fragment and the grid benefits from K splits.
        config = NvFp4GemmConfig(
            group_tile_n=16,
            stage_k=128,
            waves_per_group_n=1,
        )
        return _split_k(config, m, n, k, 8 * num_cu, 16)

    if (m <= 16 and n <= 32 * num_cu) or (m <= 64 and n <= 16 * num_cu):
        # A standard-width tile leaves too few workgroups at small M. Keep
        # narrow fragments in registers and use K splits to fill the GPU.
        config = NvFp4GemmConfig(
            group_tile_n=16,
            stage_k=128,
            waves_per_group_n=1,
            right_in_registers=True,
            lds_mode="baseline",
        )
        return _split_k(config, m, n, k, 8 * num_cu, 16)

    if (
        112 <= m <= 128
        and n <= 32 * num_cu
        and n % 32 == 0
        and k >= 4096
        and k % 512 == 0
    ):
        config = NvFp4GemmConfig(
            group_tile_m=32,
            group_tile_n=32,
            stage_k=64,
        )
        if n <= 16 * num_cu:
            return _split_k(config, m, n, k, 4 * num_cu, 8)
        return _split_k(config, m, n, k, 12 * num_cu, 4)

    if n <= 16 * num_cu:
        if n % 32:
            # With a partial column tile, avoid cooperative LDS staging
            # across padded columns. A shorter K stage limits register pressure.
            config = NvFp4GemmConfig(
                group_tile_n=32,
                waves_per_group_n=1,
                right_in_registers=True,
                lds_mode="baseline",
            )
            return _split_k(config, m, n, k, 128 * num_cu, 16)
        config = NvFp4GemmConfig(
            group_tile_m=64,
            group_tile_n=32,
            stage_k=32,
            waves_per_group_n=1,
        )
        return _split_k(config, m, n, k, 4 * num_cu, 8)

    if m <= 16:
        if (
            m == 1
            and 192 * num_cu <= n <= 320 * num_cu
            and 12288 <= k <= 16384
            and k % 128 == 0
        ):
            return NvFp4GemmConfig(
                group_tile_n=16,
                stage_k=128,
                waves_per_group_n=1,
                k_unroll=1,
            )
        if (
            m == 1
            and 352 * num_cu < n < 384 * num_cu
            and 4096 <= k <= 6144
            and k % 256 == 0
        ):
            return NvFp4GemmConfig(
                group_tile_n=16,
                stage_k=128,
                waves_per_group_n=1,
                split_k=2,
                k_unroll=1,
            )
        if m == 1 and 384 * num_cu <= n <= 448 * num_cu and k >= 24576 and k % 128 == 0:
            return NvFp4GemmConfig(
                group_tile_n=32,
                stage_k=128,
                right_in_registers=True,
                lds_mode="baseline",
            )
        if (
            m == 1
            and (
                512 * num_cu <= n < 768 * num_cu or 1024 * num_cu <= n <= 1536 * num_cu
            )
            and 4096 <= k <= 6144
            and k % 128 == 0
        ):
            return NvFp4GemmConfig(
                group_tile_n=16,
                stage_k=128,
                waves_per_group_n=1,
            )
        if n >= 256 * num_cu and k <= 8192:
            return NvFp4GemmConfig(
                group_tile_n=32,
                stage_k=128,
                waves_per_group_n=2 if m == 1 and n <= 352 * num_cu else 1,
            )
        if k > 8192 and n >= 64 * num_cu:
            return _split_k(
                NvFp4GemmConfig(
                    group_tile_n=32,
                    waves_per_group_n=1,
                    right_in_registers=True,
                    lds_mode="baseline",
                ),
                m,
                n,
                k,
                12 * num_cu,
                2,
            )
        return _split_k(NvFp4GemmConfig(), m, n, k, 2 * num_cu, 4)

    if m <= 32 and n >= 64 * num_cu and k > 8192:
        return NvFp4GemmConfig(
            group_tile_m=32,
            waves_per_group_n=4,
            split_k=4,
            right_cache_modifier=2,
        )
    if m <= 48 and n < 64 * num_cu:
        config = NvFp4GemmConfig(
            group_tile_m=32,
            group_tile_n=32,
            waves_per_group_n=1,
            wave_groups_n=2,
        )
        return _split_k(config, m, n, k, 4 * num_cu, 4)
    if (
        56 <= m <= 64
        and 256 * num_cu <= n <= 384 * num_cu
        and n % 128 == 0
        and k >= 16384
        and k % 128 == 0
    ):
        # A deeper stage and two splits amortize long-K staging for one row tile.
        return NvFp4GemmConfig(
            group_tile_m=64,
            group_tile_n=128,
            waves_per_group_m=2,
            split_k=2,
        )
    if 112 <= m <= 128 and k % 128 == 0:
        split_prefill = (64 * num_cu <= n < 128 * num_cu and k >= 4096) or (
            256 * num_cu <= n <= 288 * num_cu and (8192 < k <= 16384 or k >= 28672)
        )
        if split_prefill:
            # Deep K benefits from splitting when the narrow column grid fits
            # in only a few waves of workgroups.
            config = NvFp4GemmConfig(
                group_tile_m=128,
                stage_k=32,
                waves_per_group_m=4,
                waves_per_group_n=1,
            )
            return _split_k(config, m, n, k, 8 * num_cu, 4)
        if 128 * num_cu <= n < 256 * num_cu and k >= 12288:
            # Power-of-two activation row strides favor LDS staging here.
            keep_a_in_registers = (
                fp8_aligned
                and m % 16 == 0
                and n % 64 == 0
                and k <= 20480
                and k % 256 == 0
                and k != 16384
            )
            return NvFp4GemmConfig(
                group_tile_m=64,
                waves_per_group_m=2,
                traversal_group_m=4,
                left_in_registers=keep_a_in_registers,
            )
        if (192 * num_cu <= n <= 512 * num_cu and k >= 2048) or (
            n >= 1024 * num_cu and 4608 <= k <= 6144
        ):
            # Give a full row tile to one workgroup and increase K depth to
            # reduce the number of staging steps.
            if k <= 8192 and 256 * num_cu <= n <= 288 * num_cu:
                return NvFp4GemmConfig(
                    group_tile_m=128,
                    group_tile_n=32,
                    waves_per_group_m=2,
                    waves_per_group_n=1,
                )
            return NvFp4GemmConfig(
                group_tile_m=128,
                waves_per_group_m=4,
                waves_per_group_n=1,
            )
    if m <= 160 and n < 128 * num_cu:
        config = NvFp4GemmConfig(group_tile_m=32, stage_k=32)
        return _split_k(config, m, n, k, 12 * num_cu, 4)
    if m <= 160:
        if m <= 32:
            tile_m = 32
        elif 64 < m <= 96 or (m > 96 and n >= 512 * num_cu):
            tile_m = 128
        else:
            tile_m = 64
        config = NvFp4GemmConfig(
            group_tile_m=tile_m,
            stage_k=32,
            waves_per_group_m=2,
            waves_per_group_n=2 if tile_m == 128 else 1,
        )
        return _split_k(config, m, n, k, 2 * num_cu, 4)

    tail_rows = m % 256
    if (
        256 < m <= 2064
        and 0 < tail_rows <= 16
        and n >= 192 * num_cu
        and n % 64 == 0
        and k >= 12288
        and k % 64 == 0
    ):
        # Give a short tail its own schedule so it does not add a padded
        # 128- or 256-row tile to the deep-K prefill GEMM.
        split_row = m - tail_rows
        bulk = select_config(split_row, n, k, num_cu)
        tail = select_config(tail_rows, n, k, num_cu, fp8_aligned=fp8_aligned)
        if isinstance(bulk, NvFp4GemmConfig) and isinstance(tail, NvFp4GemmConfig):
            return NvFp4RowSplitConfig(split_row, bulk, tail)

    if m >= 1536 and 192 * num_cu <= n <= 512 * num_cu and k == 2048:
        tile_aligned = fp8_aligned and m % 64 == 0 and n % 64 == 0
        if m >= 4096 and (not tile_aligned or n < 224 * num_cu or m > 8192):
            return None
        # A smaller tile keeps more workgroups resident when K reuse is short.
        return NvFp4GemmConfig(
            group_tile_m=64,
            waves_per_group_m=2,
            traversal_group_m=4,
        )
    if m >= 2048 and 224 * num_cu <= n <= 320 * num_cu and k >= 28672:
        if fp8_aligned and m % 256 == 0 and m <= 3072 and n % 64 == 0 and k % 256 == 0:
            # Mid-sized deep-K prefills still have enough CUs to reuse the
            # wider tile, and a four-step unroll with a cached palette keeps
            # the long weight stream ahead of the WMMA pipeline.
            return NvFp4GemmConfig(
                group_tile_m=128,
                group_tile_n=128,
                waves_per_group_m=4,
                waves_per_group_n=2,
                traversal_group_m=4,
                k_unroll=4,
                left_in_registers=False,
                palette_in_lds=True,
            )
        return NvFp4GemmConfig(
            group_tile_m=128,
            group_tile_n=128,
            waves_per_group_m=4,
            traversal_group_m=4,
            left_in_registers=False,
        )
    if 480 <= m <= 512 and k % 64 == 0:
        if 16 * num_cu < n <= 32 * num_cu and k >= 4096:
            return NvFp4GemmConfig(
                group_tile_m=64,
                waves_per_group_m=2,
                traversal_group_m=4,
            )
        if 80 * num_cu <= n < 128 * num_cu and 7168 <= k <= 10240:
            return NvFp4GemmConfig(
                group_tile_m=128,
                stage_k=32,
                waves_per_group_m=4,
                waves_per_group_n=1,
                traversal_group_m=4,
            )
        if 256 * num_cu <= n <= 512 * num_cu and 3072 <= k <= 4096:
            return NvFp4GemmConfig(
                group_tile_m=128,
                waves_per_group_m=4,
                waves_per_group_n=1,
                traversal_group_m=4,
            )
        if 384 * num_cu <= n <= 416 * num_cu and 26624 <= k <= 28672:
            deep_unroll = fp8_aligned and m % 16 == 0 and n % 128 == 0 and k % 256 == 0
            return NvFp4GemmConfig(
                group_tile_m=128,
                group_tile_n=128,
                waves_per_group_m=2,
                waves_per_group_n=4,
                traversal_group_m=4,
                k_unroll=4 if deep_unroll else 2,
                left_in_registers=False,
            )
    if (
        1024 <= m <= 4096
        and 80 * num_cu <= n <= 112 * num_cu
        and 8192 <= k <= 10240
        and k % 64 == 0
    ):
        return NvFp4GemmConfig(
            group_tile_m=64,
            waves_per_group_m=2,
            traversal_group_m=4,
        )
    if 128 * num_cu <= n <= 512 * num_cu and k <= 4096 and m < 1024:
        # Short K leaves less time to amortize the large tiles' staging cost.
        if m <= 320 and n % 192 == 0:
            return NvFp4GemmConfig(
                group_tile_m=128,
                group_tile_n=192,
                stage_k=32,
                waves_per_group_m=2,
                waves_per_group_n=4,
                traversal_group_m=4,
                left_in_registers=False,
            )
        return NvFp4GemmConfig(
            group_tile_m=64,
            stage_k=32,
            waves_per_group_m=2,
            waves_per_group_n=1,
        )

    # Once the grid can fill the GPU without K splits, taller tiles amortize
    # NVFP4 decode. Prefer a smaller tile on short projections to keep the
    # number of independent workgroups up.
    if cdiv(m, 256) * cdiv(n, 128) < 2 * num_cu:
        return NvFp4GemmConfig(
            group_tile_m=128 if m > 320 else 64,
            stage_k=32 if m > 320 else 64,
            waves_per_group_m=2,
            traversal_group_m=4,
            left_in_registers=False,
        )
    # Avoid an extra 128 padded rows at a tile boundary unless M is
    # large enough to amortize them.
    tall = m >= 1024 or (m >= 192 and cdiv(m, 256) * 2 == cdiv(m, 128))
    tile_m = 256 if tall else 128
    return NvFp4GemmConfig(
        group_tile_m=tile_m,
        group_tile_n=64 if not tall and k > 8192 else 128,
        stage_k=64 if tile_m == 256 else 32,
        waves_per_group_m=4 if tile_m == 256 else 2,
        k_unroll=1 if tile_m == 256 else 2,
        traversal_group_m=4,
        left_in_registers=False,
    )


def _lookup(word):
    low, high = fx.Uint32(0x3C383000), fx.Uint32(0x4C484440)
    selectors = word & 0x07070707
    first = fx.Uint32(fx.rocdl.perm_b32(high, low, selectors)) | (
        (word & 0x08080808) << 4
    )
    second = fx.Uint32(fx.rocdl.perm_b32(high, low, (word >> 4) & 0x07070707)) | (
        word & fx.Uint32(0x80808080)
    )
    return first, second


def _load_multiplier(multiplier):
    multiplier = fx.make_view(fx.get_iter(multiplier), fx.make_layout(1, 1))
    factor = fx.make_fragment_like(multiplier)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy(32), fx.Float32), multiplier, factor)
    return fx.Float32(factor[0])


def _decode_word(word):
    pair = fx.make_rmem_tensor(2, fx.Uint32)
    first, second = _lookup(word)
    pair[0] = first
    pair[1] = second
    decoded = fx.make_rmem_tensor(8, fx.Float8E4M3FN)
    decoded.store(pair.load().bitcast(fx.Float8E4M3FN))
    return decoded


def _scale_value(byte):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.cvt.f32.fp8",
            [byte.ir_value(), fx.Int32(0).ir_value()],
            [],
            [],
        )
    )


def _output_slot(column, item, slots_per_column):
    slot_index = column * slots_per_column + item
    return slot_index


def _epilogue(value, factor):
    scaled = value * factor
    return scaled


_compiled_wmmas: dict[
    tuple[torch.device, torch.dtype, int, int, int, NvFp4GemmConfig],
    Callable[..., None],
] = {}


def _operand_mode(mode, is_b):
    if mode in ("swizzle_a", "swizzle_b"):
        return "swizzle" if is_b == (mode == "swizzle_b") else "padding"
    return mode


def _uses_xor(mode, width):
    return mode == "swizzle" and width in (64, 128)


def _lds_rows(rows, width, mode, is_b):
    """The A and decoded B arrays both store one byte per FP8 element."""
    mode = _operand_mode(mode, is_b)
    if mode == "baseline" or _uses_xor(mode, width):
        return rows, width, width
    pitch = width + (16 if mode == "pad16" else 8)
    if mode == "swizzle" and width == 32:
        # K32 has four A producers and two single-group B producers per row.
        if is_b:
            # TODO 1. Fill in b_strides. See the lesson README.
            b_strides = None
            if b_strides is None:
                raise NotImplementedError("Fill in b_strides.")
            return (2, 2, 2, rows // 8), b_strides, pitch
        # TODO 2. Fill in a_strides. See the lesson README.
        a_strides = None
        if a_strides is None:
            raise NotImplementedError("Fill in a_strides.")
        return (2, 2, 2, rows // 8), a_strides, pitch
    if is_b and mode == "padding_swizzle":
        return (2, 2, 2, rows // 8), (4 * pitch, 2 * pitch, pitch, 8 * pitch), pitch
    return rows, pitch, pitch


def _chunk_bits(width):
    # The K8 fragment stays contiguous. Offset bit 7 starts the next 128 bytes.
    # TODO 3. Fill in chunk_bits. See the lesson README.
    chunk_bits = None
    if chunk_bits is None:
        raise NotImplementedError("Fill in chunk_bits.")
    return chunk_bits


def _stage_layout(tile, mode, width):
    if fx.const_expr(not _uses_xor(mode, width)):
        return tile
    bits = _chunk_bits(width)
    xor = fx.static(fx.SwizzleType.get(bits, 3, 4))
    layout = fx.make_composed_layout(xor, 0, tile.layout)
    return fx.make_view(fx.get_iter(tile), layout)


def _copy_valid_columns(atom, source, destination, coordinates, extent, width):
    """Guard the contiguous axis with one predicate per copy atom."""
    values = fx.size(coordinates.shape[0]).to_py_value()
    rest_rows = fx.size(coordinates.shape[1]).to_py_value()
    rest_columns = fx.size(coordinates.shape[2]).to_py_value()
    atoms = values // width
    # The leading value mode stores a predicate for each copy atom.
    predicate = fx.make_rmem_tensor(
        fx.make_layout(
            ((1, atoms), rest_rows, rest_columns), ((0, 1), atoms, atoms * rest_rows)
        ),
        fx.Boolean,
    )
    for z in fx.range_constexpr(rest_columns):
        for y in fx.range_constexpr(rest_rows):
            for x in fx.range_constexpr(atoms):
                coordinate = coordinates[(x * width, y, z)]
                column = fx.get_scalar(coordinate[1])
                predicate[(x, y, z)] = column + width <= extent
    fx.copy(atom, source, destination, pred=predicate)


def _slot_view(view, index, stride):
    # Move the base pointer, leaving the XOR relative to the selected slot.
    return fx.make_view(fx.get_iter(view) + index * stride, view.layout)


def _lds_slot(relative_tile, buffers):
    buffer_index = relative_tile % buffers
    return buffer_index


def _create_staging_views(
    a_group_global_view,
    GROUP_TILE_M,
    GROUP_TILE_N,
    STAGE_K,
    LEFT_IN_REGISTERS,
    WAVE_GROUPS_M,
    WAVE_GROUPS_N,
    group_row,
    group_col,
    RIGHT_IN_REGISTERS,
    a_lds_row_layout,
    b_lds_row_layout,
    element_type,
    shared,
    LDS_BUFFERS,
):
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    a_rows, a_strides, a_pitch = a_lds_row_layout

    @fx.struct
    class ASharedStorage:
        a: fx.Array[
            element_type, LDS_BUFFERS * WAVE_GROUPS * GROUP_TILE_M * a_pitch, 16
        ]

    if fx.const_expr(not RIGHT_IN_REGISTERS):
        row_shape, row_strides, row_pitch = b_lds_row_layout
        b_group_size = row_pitch * GROUP_TILE_N

        @fx.struct
        class BSharedStorage:
            b: fx.Array[element_type, LDS_BUFFERS * WAVE_GROUPS * b_group_size, 16]

        @fx.struct
        class BothSharedStorage:
            a: fx.Array[
                element_type,
                LDS_BUFFERS * WAVE_GROUPS * GROUP_TILE_M * a_pitch,
                16,
            ]
            b: fx.Array[element_type, LDS_BUFFERS * WAVE_GROUPS * b_group_size, 16]

    if fx.const_expr(not LEFT_IN_REGISTERS and not RIGHT_IN_REGISTERS):
        lds = shared.allocate(BothSharedStorage).peek()
    elif fx.const_expr(not LEFT_IN_REGISTERS):
        lds = shared.allocate(ASharedStorage).peek()
    elif fx.const_expr(not RIGHT_IN_REGISTERS):
        lds = shared.allocate(BSharedStorage).peek()

    a_group_staging_view = a_group_global_view
    if fx.const_expr(not LEFT_IN_REGISTERS):
        a_lds_all = lds.a.view(
            fx.make_layout(
                (WAVE_GROUPS_M, WAVE_GROUPS_N, a_rows, STAGE_K),
                (
                    WAVE_GROUPS_N * GROUP_TILE_M * a_pitch,
                    GROUP_TILE_M * a_pitch,
                    a_strides,
                    1,
                ),
            )
        )
        a_group_staging_view = fx.slice(a_lds_all, (group_row, group_col, None, None))
    b_group_staging_view = None
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        # B always has logical (N, K) order within one slot.
        b_lds_all = lds.b.view(
            fx.make_layout(
                (WAVE_GROUPS_M, WAVE_GROUPS_N, row_shape, STAGE_K),
                (WAVE_GROUPS_N * b_group_size, b_group_size, row_strides, 1),
            )
        )
        b_group_staging_view = fx.slice(b_lds_all, (group_row, group_col, None, None))
    return a_group_staging_view, b_group_staging_view


def _paired_tile(rows, cols, depth, waves_m, waves_n, unroll, reg_a, buffers):
    """Choose the global-to-LDS copy width before lowering the kernel."""
    # A pair spans K32 and stays within one column. Require full copy rounds.
    pair_k = 2 * NVFP4_GROUP_SIZE
    threads = 32 * waves_m * waves_n
    if depth % pair_k or (cols * (depth // pair_k)) % threads:
        return False
    # The R9700 sweep favored one group per load on taller tiles and K32
    # tiles above 64 rows, even when the pairs divided evenly.
    if rows <= 64 or (rows in (96, 128) and depth == 64):
        return True
    # The M=256 down projection also benefits from this deeper stage.
    return (
        (rows, cols, depth) == (128, 64, 128)
        and (waves_m, waves_n) == (2, 2)
        and unroll == 1
        and not reg_a
        and buffers == 1
    )


@flyc.kernel
def _rdna4_nvfp4_wmma(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    tensor_factor: fx.Tensor,
    c: fx.Tensor,
    partials,
    counters,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    GROUP_TILE_M: fx.Constexpr,
    GROUP_TILE_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    WAVE_GROUPS_M: fx.Constexpr,
    WAVE_GROUPS_N: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_IN_REGISTERS: fx.Constexpr,
    RIGHT_IN_REGISTERS: fx.Constexpr,
    LDS_MODE: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    WORKGROUP_SPLIT_K: fx.Constexpr,
    PALETTE_IN_LDS: fx.Constexpr,
    LDS_BUFFERS: fx.Constexpr,
):
    MMA_M, MMA_N, MMA_K = 16, 16, 16
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    staging_group = fx.thread_idx.x // THREADS_PER_GROUP
    wave_group = staging_group // WORKGROUP_SPLIT_K
    workgroup_split = staging_group % WORKGROUP_SPLIT_K
    thread_id_in_wave_group = fx.thread_idx.x % THREADS_PER_GROUP
    lds_address_spaces = ir.ArrayAttr.get(
        [ir.Attribute.parse("#gpu.address_space<workgroup>")]
    )
    if fx.const_expr(WORKGROUP_SPLIT_K > 1):
        barrier_scope = (
            gpu.BarrierScope.Subgroup
            if THREADS_PER_GROUP == 32
            else gpu.BarrierScope.Workgroup
        )
    else:
        barrier_scope = (
            gpu.BarrierScope.Subgroup
            if WAVE_GROUPS > 1 and THREADS_PER_GROUP == 32
            else gpu.BarrierScope.Workgroup
        )

    def lds_barrier():
        # LDS-only ordering; global split-K publication keeps its agent atomics.
        if fx.const_expr(not LEFT_IN_REGISTERS or not RIGHT_IN_REGISTERS):
            fx.barrier(address_spaces=lds_address_spaces, scope=barrier_scope)

    m = fx.get_scalar(a.shape[0])
    element_type = a.element_type

    # 1. Bound the physical buffers. Whole rows past M or K land beyond them.
    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    SCALE_ROWS = k // NVFP4_GROUP_SIZE
    c_buffer = fx.rocdl.make_buffer_tensor(c, max_size=False)
    a_global_view = fx.make_view(
        fx.get_iter(a_buffer),
        fx.make_layout((m, k), (k, 1)),
    )
    c_global_view = fx.make_view(
        fx.get_iter(c_buffer),
        fx.make_layout((m, n), (n, 1)),
    )
    # Coordinate views are needed only where a contiguous axis can cross rows.
    REAL_K_STAGES = fx.ceildiv(k, STAGE_K).value
    HAS_EMPTY_K_STAGES = REAL_K_STAGES % (SPLIT_K * WORKGROUP_SPLIT_K) != 0
    HAS_K_TAIL = k % STAGE_K != 0
    HAS_N_TAIL = n % BLOCK_N != 0
    # Register staging always reads the 32-bit half owned by the lane.
    groups_per_load = 1
    if fx.const_expr(
        not RIGHT_IN_REGISTERS
        and _paired_tile(
            GROUP_TILE_M,
            GROUP_TILE_N,
            STAGE_K,
            WAVES_M,
            WAVES_N,
            K_UNROLL,
            LEFT_IN_REGISTERS,
            LDS_BUFFERS,
        )
        and not HAS_N_TAIL
        and k % (STAGE_K * K_UNROLL * SPLIT_K * WORKGROUP_SPLIT_K) == 0
    ):
        # Two K16 groups share one vector weight load and one scale load.
        groups_per_load = 2

    # Each physical N64 x K64 panel contains four K16 groups per channel.
    weight_buffer = fx.rocdl.make_buffer_tensor(b_packed, max_size=False)
    scale_buffer = fx.rocdl.make_buffer_tensor(b_scales, max_size=False)
    n_panels = fx.get_scalar(fx.ceil_div(n, 64))
    k_tiles = fx.get_scalar(fx.ceil_div(k, 64))
    packed_columns = (64, n_panels)
    packed_k_groups = (4 // groups_per_load, k_tiles)
    packed_width = 8 * groups_per_load
    b_global_view = fx.make_view(
        fx.get_iter(weight_buffer),
        fx.make_layout(
            (packed_columns, packed_k_groups, packed_width),
            ((32, k_tiles * 2048), (packed_width, 2048), 1),
        ),
    )
    scale_global_view = fx.make_view(
        fx.get_iter(scale_buffer),
        fx.make_layout(
            (packed_columns, packed_k_groups, groups_per_load),
            ((4, k_tiles * 256), (groups_per_load, 256), 1),
        ),
    )
    REPACKED_K_GROUPS = STAGE_K // NVFP4_GROUP_SIZE
    loads_k = REPACKED_K_GROUPS // groups_per_load
    b_global_tiles = fx.flat_divide(
        b_global_view, (GROUP_TILE_N, loads_k, 8 * groups_per_load)
    )
    scale_global_tiles = fx.flat_divide(
        scale_global_view, (GROUP_TILE_N, loads_k, groups_per_load)
    )
    if fx.const_expr(HAS_K_TAIL):
        a_coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((m, k))
        )
        a_coordinate_tiles = fx.flat_divide(a_coordinates, (BLOCK_M, STAGE_K))
    if fx.const_expr(HAS_N_TAIL):
        c_coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((m, n))
        )
        c_coordinate_tiles = fx.flat_divide(c_coordinates, (BLOCK_M, BLOCK_N))
    # 2. Decode block traversal separately from groups inside the block.
    group_layout = fx.make_layout((WAVE_GROUPS_M, WAVE_GROUPS_N), (WAVE_GROUPS_N, 1))
    group_coords = fx.idx2crd(wave_group, group_layout)
    group_row = fx.get_scalar(group_coords[0])
    group_col = fx.get_scalar(group_coords[1])

    c_block_tiles = fx.flat_divide(c_global_view, (BLOCK_M, BLOCK_N))
    blocks_m = fx.ceildiv(m, BLOCK_M)
    blocks_n = (n + BLOCK_N - 1) // BLOCK_N
    # Splits are consecutive. Within each row group M advances before N.
    group_count = fx.ceildiv(blocks_m, GROUP_M)
    block_layout = fx.make_ordered_layout(
        (SPLIT_K, GROUP_M * blocks_n, group_count), (0, 1, 2)
    )
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    split_id = fx.get_scalar(block_coords[0])
    tile_in_group = fx.get_scalar(block_coords[1])
    first_row = fx.get_scalar(block_coords[2]) * GROUP_M
    if fx.const_expr(GROUP_M == 1):
        block_row = first_row
        block_col = fx.Int32(tile_in_group)
    else:
        rows_left = blocks_m - first_row
        row_count = (rows_left < GROUP_M).select(rows_left, fx.Int32(GROUP_M))
        row_group_layout = fx.make_ordered_layout((row_count, blocks_n), (0, 1))
        tile_coords = fx.idx2crd(tile_in_group, row_group_layout)
        block_row = first_row + fx.get_scalar(tile_coords[0])
        block_col = fx.Int32(fx.get_scalar(tile_coords[1]))

    # Select the complete block output, then this group's output tile.
    c_block_view = fx.slice(c_block_tiles, (None, None, block_row, block_col))
    c_group_tiles = fx.flat_divide(c_block_view, (GROUP_TILE_M, GROUP_TILE_N))
    c_group_view = fx.slice(c_group_tiles, (None, None, group_row, group_col))

    output_group_row = block_row * WAVE_GROUPS_M + group_row
    output_group_col = block_col * WAVE_GROUPS_N + group_col
    flat_group_id = output_group_row * (blocks_n * WAVE_GROUPS_N) + output_group_col

    # A block tiles cover the output rows for one K stage.
    a_block_tiles = fx.flat_divide(a_global_view, (BLOCK_M, STAGE_K))

    mma_atom = fx.make_mma_atom(
        fx.rocdl.WMMA(MMA_M, MMA_N, MMA_K, element_type, fx.Float32)
    )
    mma = fx.make_tiled_mma(
        mma_atom, fx.make_layout((WAVES_M, WAVES_N, 1), (1, WAVES_M, 0))
    )
    copy_64b = fx.make_copy_atom(fx.UniversalCopy(64), element_type)
    copy_8b = fx.make_copy_atom(fx.UniversalCopy(8), element_type)

    # The first global A tile supplies the full-stage shape (GROUP_TILE_M, STAGE_K).
    # load_stage selects the actual source using block_row, group_row, and tile_k.
    a_block_model = fx.slice(a_block_tiles, (None, None, 0, 0))
    a_group_models = fx.flat_divide(a_block_model, (GROUP_TILE_M, STAGE_K))
    a_group_global_view = fx.slice(a_group_models, (None, None, 0, 0))

    a_lds_row_layout = _lds_rows(GROUP_TILE_M, STAGE_K, LDS_MODE, False)
    b_lds_row_layout = _lds_rows(GROUP_TILE_N, STAGE_K, LDS_MODE, True)
    mode_a = _operand_mode(LDS_MODE, False)
    mode_b = _operand_mode(LDS_MODE, True)
    read_a = (
        copy_64b if _uses_xor(mode_a, STAGE_K) and not LEFT_IN_REGISTERS else copy_8b
    )
    read_b = (
        copy_64b if _uses_xor(mode_b, STAGE_K) and not RIGHT_IN_REGISTERS else copy_8b
    )

    # Direct A uses the global shape model and skips LDS allocation for A.
    shared = fx.SharedAllocator()
    a_group_staging_view, b_group_staging_view = _create_staging_views(
        a_group_global_view,
        GROUP_TILE_M,
        GROUP_TILE_N,
        STAGE_K,
        LEFT_IN_REGISTERS,
        WAVE_GROUPS_M * WORKGROUP_SPLIT_K,
        WAVE_GROUPS_N,
        group_row * WORKGROUP_SPLIT_K + workgroup_split,
        group_col,
        RIGHT_IN_REGISTERS,
        a_lds_row_layout,
        b_lds_row_layout,
        element_type,
        shared,
        LDS_BUFFERS,
    )

    if fx.const_expr(not LEFT_IN_REGISTERS):
        a_group_staging_view = _stage_layout(a_group_staging_view, mode_a, STAGE_K)
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        b_group_staging_view = _stage_layout(b_group_staging_view, mode_b, STAGE_K)

    thread_mma = mma.thr_slice(thread_id_in_wave_group)
    c_accum = thread_mma.make_fragment_C(c_group_view)
    ACCUMULATOR_VALUES = fx.size(c_accum.shape).to_py_value()
    c_accum.fill(0)

    # Copy A from global memory into the staging registers.
    staging_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    a_gmem_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy64b(LEFT_CACHE_MODIFIER), element_type
    )
    if fx.const_expr(LEFT_IN_REGISTERS):
        # Allocate per-thread registers for two full A stages in WMMA layout.
        # Staging holds the next load while compute holds the current stage.
        a_staging_fragment = thread_mma.make_fragment_A(a_group_global_view)
        a_compute_fragment = fx.make_fragment_like(a_staging_fragment)
        a_global_thread_copy = fx.make_tiled_copy_A(a_gmem_load, mma).get_slice(
            thread_id_in_wave_group
        )
    else:
        # Cooperatively load contiguous K chunks for the selected A layout in LDS.
        a_staging_thread_layout = fx.make_ordered_layout(
            (THREADS_PER_GROUP // (STAGE_K // 8), STAGE_K // 8),
            (1, 0),
        )
        a_staging_copy_tile, a_staging_copy_tv = fx.make_layout_tv(
            a_staging_thread_layout, staging_value_layout
        )
        a_staging_thread_copy = fx.make_tiled_copy(
            copy_64b, a_staging_copy_tv, a_staging_copy_tile
        ).get_slice(thread_id_in_wave_group)
        a_staging_destination = a_staging_thread_copy.partition_D(a_group_staging_view)
        a_staging_fragment = fx.make_fragment_like(a_staging_destination)
        a_global_thread_copy = fx.make_tiled_copy(
            a_gmem_load, a_staging_copy_tv, a_staging_copy_tile
        ).get_slice(thread_id_in_wave_group)

    a_global_destination = a_global_thread_copy.retile(a_staging_fragment)

    # A copy slice owns one column and one K16 group (two for paired loads).
    b_thread_layout = fx.make_ordered_layout((GROUP_TILE_N, loads_k, 1), (1, 0, 2))
    if fx.const_expr(groups_per_load == 2):
        weight_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
        scale_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy16b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
    else:
        weight_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy64b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
        scale_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy8b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
    weight_value_layout = fx.make_ordered_layout((1, 1, 8 * groups_per_load), (2, 1, 0))
    weight_tile, weight_tv = fx.make_layout_tv(b_thread_layout, weight_value_layout)
    weight_plan = fx.make_tiled_copy(weight_atom, weight_tv, weight_tile)
    scale_value_layout = fx.make_ordered_layout((1, 1, groups_per_load), (2, 1, 0))
    scale_tile, scale_tv = fx.make_layout_tv(b_thread_layout, scale_value_layout)
    scale_plan = fx.make_tiled_copy(scale_atom, scale_tv, scale_tile)

    if fx.const_expr(not RIGHT_IN_REGISTERS):
        # Each lane stages whole scale blocks. Adjacent blocks of one column
        # are consecutive within a packed tile and in the stage's LDS layout.
        REPACKED_GROUPS = GROUP_TILE_N * REPACKED_K_GROUPS
        GROUPS_PER_WAVE_GROUP_LOAD = THREADS_PER_GROUP * groups_per_load
        LOADS_PER_THREAD = fx.ceildiv(REPACKED_GROUPS, GROUPS_PER_WAVE_GROUP_LOAD).value
        GROUPS_PER_THREAD = LOADS_PER_THREAD * groups_per_load
        repacked_words = fx.make_rmem_tensor(2 * GROUPS_PER_THREAD, fx.Uint32)
        repacked_scales = fx.make_rmem_tensor(GROUPS_PER_THREAD, fx.Uint8)

    # MMA copies for A and B.
    a_group_staging_tiled = fx.flat_divide(a_group_staging_view, (GROUP_TILE_M, MMA_K))
    a_group_staging_mma_initial_view = fx.slice(
        a_group_staging_tiled, (None, None, 0, 0)
    )
    # WMMA consumes one MMA_K step at a time.
    a_r_tile = thread_mma.make_fragment_A(a_group_staging_mma_initial_view)
    if fx.const_expr(LEFT_IN_REGISTERS):
        # Divide the three fragment axes into three inner and three outer axes.
        # For example, (8, 2, 2) becomes (8, 2, 1, 1, 1, 2) for two K steps.
        a_compute_tiled = fx.flat_divide(
            a_compute_fragment, (8, GROUP_TILE_M // (MMA_M * WAVES_M), 1)
        )
        a_r_destination = a_r_tile
    else:
        a_lds2reg_thread_copy = fx.make_tiled_copy_A(read_a, mma).get_slice(
            thread_id_in_wave_group
        )
        a_r_destination = a_lds2reg_thread_copy.retile(a_r_tile)

    # gfx12 lanes 0 and 16 own different K8 halves of the same channel.
    B_COLUMNS_PER_THREAD = GROUP_TILE_N // (MMA_N * WAVES_N)
    wave_n = thread_id_in_wave_group // 32 // WAVES_M
    b_first_column = wave_n * MMA_N + thread_id_in_wave_group % MMA_N
    if fx.const_expr(RIGHT_IN_REGISTERS):
        # A typed shape model gives the WMMA register layout of (N,K).
        b_group_model = fx.make_view(
            fx.get_iter(a_group_staging_view),
            fx.make_layout((GROUP_TILE_N, STAGE_K), (1, GROUP_TILE_N)),
        )
        b_stage_model = fx.flat_divide(b_group_model, (GROUP_TILE_N, MMA_K))
        b_r_tile = thread_mma.make_fragment_B(
            fx.slice(b_stage_model, (None, None, 0, 0))
        )
        b_r_destination = b_r_tile
        b_compute_fragment = thread_mma.make_fragment_B(b_group_model)
        B_REGISTER_SCALE_SLOTS = STAGE_K // NVFP4_GROUP_SIZE
        b_register_codes = fx.make_rmem_tensor(
            B_REGISTER_SCALE_SLOTS * B_COLUMNS_PER_THREAD, fx.Uint32
        )
        b_register_scale_bytes = fx.make_rmem_tensor(
            B_REGISTER_SCALE_SLOTS * B_COLUMNS_PER_THREAD, fx.Uint8
        )
        b_compute_tiled = fx.flat_divide(
            b_compute_fragment, (8, B_COLUMNS_PER_THREAD, 1)
        )
        current_scales = fx.make_fragment_like(b_register_scale_bytes)
    else:
        row_shape, row_strides, _ = b_lds_row_layout
        # Publish the matching block scales with the decoded words.
        scale_count = GROUP_TILE_N * REPACKED_K_GROUPS
        scale_storage = shared.allocate(
            fx.Array[
                fx.Uint8,
                LDS_BUFFERS * WAVE_GROUPS * WORKGROUP_SPLIT_K * scale_count,
                16,
            ]
        ).peek()
        scale_stage = scale_storage.view(
            fx.make_layout(
                (
                    LDS_BUFFERS * WAVE_GROUPS * WORKGROUP_SPLIT_K,
                    GROUP_TILE_N,
                    REPACKED_K_GROUPS,
                ),
                (scale_count, REPACKED_K_GROUPS, 1),
            )
        )
        # Publish one decoded K8 word at a time into the existing LDS layout.
        b_lds_view = fx.make_view(
            fx.get_iter(b_group_staging_view),
            fx.make_layout((row_shape, REPACKED_K_GROUPS, 16), (row_strides, 16, 1)),
        )
        b_lds_view = _stage_layout(b_lds_view, mode_b, STAGE_K)
        b_lds_words = fx.flat_divide(b_lds_view, (GROUP_TILE_N, REPACKED_K_GROUPS, 8))
        b_lds_thread_layout = fx.make_ordered_layout(
            (GROUP_TILE_N, REPACKED_K_GROUPS, 1), (1, 0, 2)
        )
        b_lds_value_layout = fx.make_ordered_layout((1, 1, 8), (2, 1, 0))
        b_lds_tile, b_lds_tv = fx.make_layout_tv(
            b_lds_thread_layout, b_lds_value_layout
        )
        b_lds_plan = fx.make_tiled_copy(copy_64b, b_lds_tv, b_lds_tile)
        b_group_staging_tiled = fx.flat_divide(
            b_group_staging_view, (GROUP_TILE_N, MMA_K)
        )

        # One K=16 slice of B determines the operand register shape.
        b_group_staging_initial_view = fx.slice(
            b_group_staging_tiled, (None, None, 0, 0)
        )

        b_group_staging2reg_copy_plan = fx.make_tiled_copy_B(read_b, mma)

        b_lds2reg_thread_copy = b_group_staging2reg_copy_plan.get_slice(
            thread_id_in_wave_group
        )

        b_r_tile = thread_mma.make_fragment_B(b_group_staging_initial_view)

        b_r_destination = b_lds2reg_thread_copy.retile(b_r_tile)

    def load_repacked(tile_k, copy_lane):
        stage = (None, None, None, output_group_col, tile_k, 0)
        weight_stage = fx.slice(b_global_tiles, stage)
        scale_input = fx.slice(scale_global_tiles, stage)
        weight_copy = weight_plan.get_slice(copy_lane)
        scale_copy = scale_plan.get_slice(copy_lane)
        weight_source = weight_copy.partition_S(weight_stage)
        scale_source = scale_copy.partition_S(scale_input)
        codes = fx.make_fragment_like(weight_source)
        scales = fx.make_fragment_like(scale_source)

        def load_group():
            fx.copy(weight_atom, weight_source, weight_copy.retile(codes))
            fx.copy(scale_atom, scale_source, scale_copy.retile(scales))

        if fx.const_expr(HAS_N_TAIL or HAS_K_TAIL):
            coords = fx.idx2crd(copy_lane, b_thread_layout)
            column = output_group_col * GROUP_TILE_N + fx.get_scalar(coords[0])
            k_group = (
                tile_k * REPACKED_K_GROUPS + fx.get_scalar(coords[1]) * groups_per_load
            )
            codes.fill(0)
            scales.fill(0)
            if (column < n) & (k_group < SCALE_ROWS):
                load_group()
        else:
            load_group()
        return codes.load().bitcast(fx.Uint32), scales

    if fx.const_expr(RIGHT_IN_REGISTERS):
        # Direct B consumes only the four bytes owned by this half-wave.
        b_half_words = fx.flat_divide(b_global_view, (1, 1, 4))
        scale_bytes = fx.flat_divide(scale_global_view, (1, 1, 1))
        half_load = fx.make_copy_atom(
            fx.rocdl.BufferCopy32b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )

    def load_repacked_registers(tile_k):
        half = thread_id_in_wave_group % 32 // 16
        for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
            column = (
                output_group_col * GROUP_TILE_N
                + b_first_column
                + column_slot * MMA_N * WAVES_N
            )
            for scale_slot in fx.range_constexpr(B_REGISTER_SCALE_SLOTS):
                group = tile_k * REPACKED_K_GROUPS + scale_slot
                slot = column_slot * B_REGISTER_SCALE_SLOTS + scale_slot
                source = fx.slice(b_half_words, (0, 0, None, column, group, half))
                scale_source = fx.slice(scale_bytes, (0, 0, None, column, group, 0))
                word = fx.make_fragment_like(source)
                scale = fx.make_fragment_like(scale_source)
                if fx.const_expr(HAS_N_TAIL or HAS_K_TAIL):
                    word.fill(0)
                    scale.fill(0)
                    if (column < n) & (group < SCALE_ROWS):
                        fx.copy(half_load, source, word)
                        fx.copy(scale_atom, scale_source, scale)
                else:
                    fx.copy(half_load, source, word)
                    fx.copy(scale_atom, scale_source, scale)
                b_register_codes[slot] = word.load().bitcast(fx.Uint32)[0]
                b_register_scale_bytes[slot] = scale[0]

    b_lane = thread_id_in_wave_group
    if fx.const_expr(LDS_MODE == "lanes" and STAGE_K == 64 and groups_per_load == 2):
        # Exchange lane bits 3 and 4 in both producer operations.
        flip = (b_lane ^ (b_lane >> 1)) & 8
        b_lane = b_lane ^ flip ^ (flip << 1)

    def load_tiled_stage(tile_k, repacked_words, repacked_scales):
        for load in fx.range_constexpr(LOADS_PER_THREAD):
            copy_lane = b_lane + load * THREADS_PER_GROUP
            valid = (
                True
                if REPACKED_GROUPS % GROUPS_PER_WAVE_GROUP_LOAD == 0
                else copy_lane * groups_per_load < REPACKED_GROUPS
            )
            if valid:
                slot = load * groups_per_load
                words, scales = load_repacked(tile_k, copy_lane)
                for word in fx.range_constexpr(2 * groups_per_load):
                    repacked_words[2 * slot + word] = words[word]
                for group in fx.range_constexpr(groups_per_load):
                    repacked_scales[slot + group] = scales[group]

    def load_nonempty_stage(tile_k):
        a_block_view = fx.slice(a_block_tiles, (None, None, block_row, tile_k))
        a_group_tiles = fx.flat_divide(a_block_view, (GROUP_TILE_M, STAGE_K))
        a_group_view = fx.slice(a_group_tiles, (None, None, group_row, 0))
        a_source = a_global_thread_copy.partition_S(a_group_view)

        if fx.const_expr(RIGHT_IN_REGISTERS):
            load_repacked_registers(tile_k)
        else:
            load_tiled_stage(tile_k, repacked_words, repacked_scales)

        if fx.const_expr(HAS_K_TAIL):
            # A's extra K columns can alias the next row, including nonfinite values.
            is_k_tail = tile_k == REAL_K_STAGES - 1
            tail = scf.IfOp(is_k_tail.ir_value(), [], has_else=True)
            with ir.InsertionPoint(tail.then_block):
                coordinate_block = fx.slice(
                    a_coordinate_tiles, (None, None, block_row, tile_k)
                )
                coordinate_groups = fx.flat_divide(
                    coordinate_block, (GROUP_TILE_M, STAGE_K)
                )
                group_coordinates = fx.slice(
                    coordinate_groups, (None, None, group_row, 0)
                )
                a_global_destination.fill(0)
                thread_coordinates = a_global_thread_copy.partition_S(group_coordinates)
                _copy_valid_columns(
                    a_gmem_load,
                    a_source,
                    a_global_destination,
                    thread_coordinates,
                    k,
                    8,
                )
                scf.yield_([])
            with ir.InsertionPoint(tail.else_block):
                fx.copy(a_gmem_load, a_source, a_global_destination)
                scf.yield_([])
        else:
            fx.copy(a_gmem_load, a_source, a_global_destination)

    def load_stage(tile_k):
        if fx.const_expr(HAS_EMPTY_K_STAGES):
            # Check the stage before slicing. A singleton K-stage stride can be zero.
            stage_exists = tile_k < REAL_K_STAGES
            a_global_destination.fill(0)
            if fx.const_expr(RIGHT_IN_REGISTERS):
                b_register_codes.fill(0)
                b_register_scale_bytes.fill(0)
            else:
                repacked_words.fill(0)
                repacked_scales.fill(0)
            if stage_exists:
                load_nonempty_stage(tile_k)
        else:
            load_nonempty_stage(tile_k)

    # The optional LDS palette now holds the 256 unscaled E4M3FN factors.
    if fx.const_expr(PALETTE_IN_LDS):
        palette_storage = shared.allocate(fx.Array[fx.Float32, 256, 16]).peek()
        palette = palette_storage.view(fx.make_layout(256, 1))

        def store_scale(index):
            palette[index] = _scale_value(fx.Int32(index))

        def populate_palette():
            block_threads = THREADS_PER_GROUP * WAVE_GROUPS * WORKGROUP_SPLIT_K
            for batch in fx.range_constexpr(fx.ceildiv(256, block_threads).value):
                index = fx.thread_idx.x + batch * block_threads
                if index < 256:
                    store_scale(index)

    def decode_scale(scale_byte):
        index = fx.Uint8(scale_byte).to(fx.Int32)
        if fx.const_expr(PALETTE_IN_LDS):
            return fx.Float32(palette[index])
        else:
            return _scale_value(index)

    groups_per_slot = WAVE_GROUPS * WORKGROUP_SPLIT_K
    a_slot_stride = groups_per_slot * GROUP_TILE_M * a_lds_row_layout[2]
    b_slot_stride = groups_per_slot * GROUP_TILE_N * b_lds_row_layout[2]

    def save_scale(group_id, byte, buffer):
        coords = fx.idx2crd(group_id, b_lds_thread_layout)
        scale_stage[
            staging_group + buffer * groups_per_slot,
            fx.get_scalar(coords[0]),
            fx.get_scalar(coords[1]),
        ] = byte

    def publish_tiled_stage(buffer, b_lds_plan):
        dest_words = _slot_view(b_lds_words, buffer, b_slot_stride)
        for load in fx.range_constexpr(LOADS_PER_THREAD):
            first_group = (b_lane + load * THREADS_PER_GROUP) * groups_per_load
            valid = (
                True
                if REPACKED_GROUPS % GROUPS_PER_WAVE_GROUP_LOAD == 0
                else first_group < REPACKED_GROUPS
            )
            if valid:
                for group in fx.range_constexpr(groups_per_load):
                    group_id = first_group + group
                    b_lds_copy = b_lds_plan.get_slice(group_id)
                    slot = load * groups_per_load + group
                    save_scale(group_id, repacked_scales[slot], buffer)
                    for word_slot in fx.range_constexpr(2):
                        word = fx.Uint32(repacked_words[2 * slot + word_slot])
                        decoded = _decode_word(word)
                        word_view = fx.slice(
                            dest_words, (None, None, None, 0, 0, word_slot)
                        )
                        b_lds_destination = b_lds_copy.partition_D(word_view)
                        fx.copy(copy_64b, decoded, b_lds_destination)

    def publish_b_registers():
        for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
            for scale_slot in fx.range_constexpr(B_REGISTER_SCALE_SLOTS):
                slot = column_slot * B_REGISTER_SCALE_SLOTS + scale_slot
                current_scales[slot] = b_register_scale_bytes[slot]
                decoded = _decode_word(fx.Uint32(b_register_codes[slot]))
                for value_id in fx.range_constexpr(8):
                    b_compute_fragment[value_id, column_slot, scale_slot] = decoded[
                        value_id
                    ]

    def publish_stage(buffer):
        if fx.const_expr(LEFT_IN_REGISTERS):
            # Make the prefetched A stage current within each lane. This frees
            # the staging registers for the next global load.
            fx.copy(copy_8b, a_staging_fragment, a_compute_fragment)
        else:
            fx.copy(
                copy_64b,
                a_staging_fragment,
                _slot_view(a_staging_destination, buffer, a_slot_stride),
            )
        if fx.const_expr(RIGHT_IN_REGISTERS):
            publish_b_registers()
        else:
            publish_tiled_stage(buffer, b_lds_plan)
        lds_barrier()

    # One K16 group contributes to one 16-column fragment at a time.
    slots_per_column = ACCUMULATOR_VALUES // B_COLUMNS_PER_THREAD

    def compute_stage(buffer):
        for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
            if fx.const_expr(LEFT_IN_REGISTERS):
                # Keep the three inner axes that match a_r_tile. The outer
                # register-slot and M axes have one tile each, so only K varies.
                # The copy below moves this chunk into a_r_tile within the lane.
                a_source = fx.slice(a_compute_tiled, (None, None, None, 0, 0, inner_k))
            else:
                a_mma_view = fx.slice(
                    _slot_view(a_group_staging_tiled, buffer, a_slot_stride),
                    (None, None, 0, inner_k),
                )
                a_source = a_lds2reg_thread_copy.partition_S(a_mma_view)
            if fx.const_expr(RIGHT_IN_REGISTERS):
                b_source = fx.slice(b_compute_tiled, (None, None, None, 0, 0, inner_k))
            else:
                b_mma_view = fx.slice(
                    _slot_view(b_group_staging_tiled, buffer, b_slot_stride),
                    (None, None, 0, inner_k),
                )
                b_source = b_lds2reg_thread_copy.partition_S(b_mma_view)
            fx.copy(read_a, a_source, a_r_destination)
            fx.copy(read_b, b_source, b_r_destination)
            for col in fx.range_constexpr(B_COLUMNS_PER_THREAD):
                if fx.const_expr(RIGHT_IN_REGISTERS):
                    byte = current_scales[col * REPACKED_K_GROUPS + inner_k]
                else:
                    column = b_first_column + col * MMA_N * WAVES_N
                    byte = scale_stage[
                        staging_group + buffer * groups_per_slot, column, inner_k
                    ]
                block_scale = decode_scale(byte)
                piece = fx.make_rmem_tensor((8, slots_per_column // 8, 1), fx.Float32)
                piece.fill(0)
                b_piece = fx.make_rmem_tensor((8, 1, 1), fx.Float8E4M3FN)
                for i in fx.range_constexpr(8):
                    b_piece[i] = b_r_tile[8 * col + i]
                fx.gemm(mma_atom, piece, a_r_tile, b_piece, piece)
                for item in fx.range_constexpr(slots_per_column):
                    slot = _output_slot(col, item, slots_per_column)
                    c_accum[slot] = fx.Float32(
                        llvm.intr_fma(
                            piece[item].ir_value(),
                            block_scale.ir_value(),
                            c_accum[slot].ir_value(),
                        )
                    )

    # Prime one stage, then prefetch the next stage before consuming the current one.
    # Equal ceiling-counted slots cover K once. Surplus stages load zeros.
    tiles_per_split = fx.ceildiv(k, STAGE_K * SPLIT_K * WORKGROUP_SPLIT_K).value
    initial_tile_k = (split_id * WORKGROUP_SPLIT_K + workgroup_split) * tiles_per_split
    if fx.const_expr(PALETTE_IN_LDS):
        populate_palette()
    load_stage(initial_tile_k)
    if fx.const_expr(PALETTE_IN_LDS):
        fx.barrier(address_spaces=lds_address_spaces, scope=gpu.BarrierScope.Workgroup)
    publish_stage(0)

    def advance(relative_tile, slot_tile):
        load_stage(initial_tile_k + relative_tile)
        compute_stage(_lds_slot(slot_tile - 1, LDS_BUFFERS))
        if fx.const_expr(LDS_BUFFERS == 1):
            lds_barrier()
        publish_stage(_lds_slot(slot_tile, LDS_BUFFERS))

    full_groups, tail_stages = divmod(tiles_per_split - 1, K_UNROLL)
    for group_k in range(full_groups):
        for step in fx.range_constexpr(K_UNROLL):
            relative_tile = group_k * K_UNROLL + step + 1
            if fx.const_expr(K_UNROLL % LDS_BUFFERS == 0):
                advance(relative_tile, step + 1)
            else:
                advance(relative_tile, relative_tile)
    for tail in fx.range_constexpr(tail_stages):
        relative_tile = full_groups * K_UNROLL + tail + 1
        advance(relative_tile, relative_tile)

    # Drain the last published stage.
    compute_stage(_lds_slot(tiles_per_split - 1, LDS_BUFFERS))
    lds_barrier()

    def store_output():
        factor = _load_multiplier(tensor_factor)
        c_registers = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
        for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
            c_registers[slot] = _epilogue(c_accum[slot], factor).to(fx.BFloat16)
        # The MMA C plan stores into this group's selected output view.
        gmem_store_16b = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        reg2gmem_copy_plan = fx.make_tiled_copy_C(gmem_store_16b, mma)
        reg2gmem_thread_copy = reg2gmem_copy_plan.get_slice(thread_id_in_wave_group)
        reg2gmem_source = reg2gmem_thread_copy.retile(c_registers)
        reg2gmem_dest = reg2gmem_thread_copy.partition_D(c_group_view)
        # Complete groups store through C's descriptor, which also handles M tails.
        if fx.const_expr(HAS_N_TAIL):
            complete_n = (output_group_col + 1) * GROUP_TILE_N <= n
            n_tile = scf.IfOp(complete_n.ir_value(), [], has_else=True)
            with ir.InsertionPoint(n_tile.then_block):
                fx.copy(gmem_store_16b, reg2gmem_source, reg2gmem_dest)
                scf.yield_([])
            with ir.InsertionPoint(n_tile.else_block):
                coordinate_block = fx.slice(
                    c_coordinate_tiles, (None, None, block_row, block_col)
                )
                coordinate_groups = fx.flat_divide(
                    coordinate_block, (GROUP_TILE_M, GROUP_TILE_N)
                )
                group_coordinates = fx.slice(
                    coordinate_groups, (None, None, group_row, group_col)
                )
                output_thread_coordinates = reg2gmem_thread_copy.partition_D(
                    group_coordinates
                )
                _copy_valid_columns(
                    gmem_store_16b,
                    reg2gmem_source,
                    reg2gmem_dest,
                    output_thread_coordinates,
                    n,
                    1,
                )
                scf.yield_([])
        else:
            fx.copy(gmem_store_16b, reg2gmem_source, reg2gmem_dest)

    def finalize_output():
        if fx.const_expr(SPLIT_K == 1):
            store_output()
        else:
            # Publish each thread's FP32 slots to the group's distinct split plane.
            tile_values = GROUP_TILE_M * GROUP_TILE_N
            thread_offset = thread_id_in_wave_group * ACCUMULATOR_VALUES
            partial_offset = (
                flat_group_id * SPLIT_K + split_id
            ) * tile_values + thread_offset
            partial_view = fx.make_view(
                fx.get_iter(partials) + partial_offset, c_accum.layout
            )
            copy_128b_f32 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
            fx.copy(copy_128b_f32, c_accum, partial_view)

            # One counter per (output tile, thread), shared by its split-K peers.
            # AcqRel publishes this thread's stores and acquires all earlier arrivals.
            counter_ptr = (
                fx.get_iter(counters)
                + flat_group_id * THREADS_PER_GROUP
                + thread_id_in_wave_group
            )
            arrived = fx.atomic_add(
                counter_ptr,
                1,
                ordering=fx.AtomicOrdering.AcqRel,
                syncscope=fx.rocdl.SyncScope.Agent,
            )
            last_arrival = arrived == SPLIT_K - 1
            finalizer = scf.IfOp(last_arrival.ir_value(), [], has_else=False)
            with ir.InsertionPoint(finalizer.then_block):
                # No polling: only the last thread for these output slots reduces.
                c_accum.fill(0)
                partial_registers = fx.make_fragment_like(c_accum)
                for part in fx.range_constexpr(SPLIT_K):
                    source_offset = (
                        flat_group_id * SPLIT_K + part
                    ) * tile_values + thread_offset
                    partial_source = fx.make_view(
                        fx.get_iter(partials) + source_offset, c_accum.layout
                    )
                    fx.copy(copy_128b_f32, partial_source, partial_registers)
                    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                        c_accum[slot] = c_accum[slot] + partial_registers[slot]
                store_output()
                scf.yield_([])

    if fx.const_expr(WORKGROUP_SPLIT_K > 1):
        tile_values = THREADS_PER_GROUP * ACCUMULATOR_VALUES
        partial_elements = WAVE_GROUPS * WORKGROUP_SPLIT_K * tile_values
        partial_storage = shared.allocate(
            fx.Array[fx.Float32, partial_elements, 16]
        ).peek()
        shared_partials = partial_storage.view(fx.make_layout(partial_elements, 1))
        thread_offset = (
            wave_group * WORKGROUP_SPLIT_K * tile_values
            + thread_id_in_wave_group * ACCUMULATOR_VALUES
        )
        first_partial = fx.get_iter(shared_partials) + thread_offset
        destination = fx.make_view(
            first_partial + workgroup_split * tile_values, c_accum.layout
        )
        copy_partial = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        fx.copy(copy_partial, c_accum, destination)
        fx.barrier(address_spaces=lds_address_spaces, scope=gpu.BarrierScope.Workgroup)
        if workgroup_split == 0:
            c_accum.fill(0)
            registers = fx.make_fragment_like(c_accum)
            for part in fx.range_constexpr(WORKGROUP_SPLIT_K):
                source = fx.make_view(
                    first_partial + part * tile_values, c_accum.layout
                )
                fx.copy(copy_partial, source, registers)
                for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                    c_accum[slot] = c_accum[slot] + registers[slot]
            finalize_output()
    else:
        finalize_output()


@flyc.jit
def _launch_nvfp4_wmma(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    tensor_factor: fx.Tensor,
    c: fx.Tensor,
    partials,
    counters,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream = fx.Stream(None),  # noqa: B008 -- native stream default
    *,
    GROUP_TILE_M: fx.Constexpr,
    GROUP_TILE_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    WAVE_GROUPS_M: fx.Constexpr,
    WAVE_GROUPS_N: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_IN_REGISTERS: fx.Constexpr,
    RIGHT_IN_REGISTERS: fx.Constexpr,
    LDS_MODE: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    WORKGROUP_SPLIT_K: fx.Constexpr,
    PALETTE_IN_LDS: fx.Constexpr,
    LDS_BUFFERS: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    THREADS_PER_BLOCK = THREADS_PER_GROUP * WAVE_GROUPS * WORKGROUP_SPLIT_K
    blocks_m = fx.ceildiv(m, BLOCK_M)
    blocks_n = fx.ceildiv(n, BLOCK_N)
    _rdna4_nvfp4_wmma(
        a,
        b_packed,
        b_scales,
        tensor_factor,
        c,
        partials,
        counters,
        n,
        k,
        GROUP_TILE_M=GROUP_TILE_M,
        GROUP_TILE_N=GROUP_TILE_N,
        STAGE_K=STAGE_K,
        WAVES_M=WAVES_M,
        WAVES_N=WAVES_N,
        WAVE_GROUPS_M=WAVE_GROUPS_M,
        WAVE_GROUPS_N=WAVE_GROUPS_N,
        K_UNROLL=K_UNROLL,
        RIGHT_CACHE_MODIFIER=RIGHT_CACHE_MODIFIER,
        LEFT_CACHE_MODIFIER=LEFT_CACHE_MODIFIER,
        LEFT_IN_REGISTERS=LEFT_IN_REGISTERS,
        RIGHT_IN_REGISTERS=RIGHT_IN_REGISTERS,
        LDS_MODE=LDS_MODE,
        GROUP_M=GROUP_M,
        SPLIT_K=SPLIT_K,
        WORKGROUP_SPLIT_K=WORKGROUP_SPLIT_K,
        PALETTE_IN_LDS=PALETTE_IN_LDS,
        LDS_BUFFERS=LDS_BUFFERS,
    ).launch(
        grid=(blocks_m * blocks_n * SPLIT_K, 1, 1),
        block=(THREADS_PER_BLOCK, 1, 1),
        stream=stream,
    )


@lru_cache(maxsize=1)
def _hip_memset_async():
    # Use the HIP runtime already linked by the ROCm build of PyTorch.
    memset = ct.CDLL(torch._C.__file__).hipMemsetAsync
    memset.argtypes = [ct.c_void_p, ct.c_int, ct.c_size_t, ct.c_void_p]
    memset.restype = ct.c_int
    return memset


def packed_wmma(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    factor: torch.Tensor,
    out: torch.Tensor,
    config: NvFp4GemmConfig,
) -> None:
    m, k = x.shape
    n = out.shape[1]
    current_stream = torch.cuda.current_stream(x.device)
    partials, counters = None, None
    if config.split_k > 1:
        # Each op owns its scratch. The clear is captured along with the launch,
        # so concurrent eager streams and separate graph pools cannot alias it.
        groups = (
            cdiv(m, config.block_m)
            * config.wave_groups_m
            * cdiv(n, config.block_n)
            * config.wave_groups_n
        )
        partials = torch.empty(
            groups * config.split_k * config.group_tile_m * config.group_tile_n,
            dtype=torch.float32,
            device=x.device,
        )
        counters = torch.empty(
            groups * config.group_threads, dtype=torch.int32, device=x.device
        )
        # HIP records a stream-ordered memset node. torch.zeros adds a fill kernel.
        status = _hip_memset_async()(
            counters.data_ptr(), 0, counters.nbytes, current_stream.cuda_stream
        )
        if status:
            raise RuntimeError(
                f"Clearing split-K counters failed with HIP error {status}"
            )
    stream = fx.Stream(current_stream)
    key = (x.device, x.dtype, n, k, x.stride(0), config)
    compiled = _compiled_wmmas.get(key)
    if compiled is not None:
        compiled(x, weight, scales, factor, out, partials, counters, n, k, stream)
        return

    # A compiled callable skips FlyDSL's Python tracing. M and scratch lengths
    # stay dynamic so layers with the same projection can share the callable.
    args = [
        flyc.from_torch_tensor(tensor, use_32bit_stride=True)
        for tensor in (x, weight, scales, factor, out)
    ]
    args[0].mark_shape_dynamic(0)
    args[4].mark_shape_dynamic(0)
    if partials is None:
        split_args = (fx.Empty(), fx.Empty())
    else:
        split_args = tuple(
            flyc.from_torch_tensor(tensor, use_32bit_stride=True).mark_shape_dynamic(0)
            for tensor in (partials, counters)
        )
    # flyc.compile also runs the kernel on this first call.
    compiled = flyc.compile(
        _launch_nvfp4_wmma,
        *args,
        *split_args,
        n,
        k,
        stream,
        GROUP_TILE_M=config.group_tile_m,
        GROUP_TILE_N=config.group_tile_n,
        STAGE_K=config.stage_k,
        WAVES_M=config.waves_per_group_m,
        WAVES_N=config.waves_per_group_n,
        WAVE_GROUPS_M=config.wave_groups_m,
        WAVE_GROUPS_N=config.wave_groups_n,
        K_UNROLL=config.k_unroll,
        RIGHT_CACHE_MODIFIER=config.right_cache_modifier,
        LEFT_CACHE_MODIFIER=config.left_cache_modifier,
        LEFT_IN_REGISTERS=config.left_in_registers,
        RIGHT_IN_REGISTERS=config.right_in_registers,
        LDS_MODE=config.lds_mode,
        GROUP_M=config.traversal_group_m,
        SPLIT_K=config.split_k,
        WORKGROUP_SPLIT_K=config.workgroup_split_k,
        PALETTE_IN_LDS=config.palette_in_lds,
        LDS_BUFFERS=config.lds_buffers,
    )
    if compiled is not None:
        _compiled_wmmas[key] = compiled


# fmt: off
# BEGIN R9700 PRESETS
PRESETS = {
    # Keys are (M, N, K). Positional arguments are tile M/N/K, waves M/N and traversal.
    (1, 5120, 17408): NvFp4GemmConfig(group_tile_n=16, waves_per_group_n=1, right_cache_modifier=4, left_cache_modifier=4, right_in_registers=True, lds_mode='baseline', workgroup_split_k=2),
    (1, 17408, 5120): NvFp4GemmConfig(group_tile_n=16, waves_per_group_n=1, right_in_registers=True, lds_mode='baseline'),
    (16, 5120, 17408): NvFp4GemmConfig(group_tile_n=16, waves_per_group_n=1, traversal_group_m=8, right_in_registers=True, lds_mode='baseline', workgroup_split_k=2),
    (16, 17408, 5120): NvFp4GemmConfig(group_tile_n=16, waves_per_group_n=1, wave_groups_n=4, right_in_registers=True, lds_mode='baseline'),
    (32, 5120, 17408): NvFp4GemmConfig(32, 64, 64, 1, 4, 1, split_k=4, right_cache_modifier=2),
    (32, 17408, 5120): NvFp4GemmConfig(32, 64, 64, 1, 4, 1),
    (48, 5120, 17408): NvFp4GemmConfig(32, 64, 64, 1, 4, 1, lds_mode="lanes"),
    (48, 17408, 5120): NvFp4GemmConfig(64, 64, 64, 2, 2, 1),
    (64, 5120, 17408): NvFp4GemmConfig(64, 64, 64, 2, 2, 1, lds_mode="lanes"),
    (64, 17408, 5120): NvFp4GemmConfig(64, 64, 64, 2, 2, 1, lds_mode="lanes"),
    (96, 5120, 17408): NvFp4GemmConfig(96, 64, 64, 2, 2, 1),
    (96, 17408, 5120): NvFp4GemmConfig(96, 64, 64, 2, 2, 4, left_in_registers=False, lds_mode="swizzle"),
    (128, 5120, 17408): NvFp4GemmConfig(64, 64, 64, 2, 2, 1, lds_mode="lanes"),
    (128, 17408, 5120): NvFp4GemmConfig(128, 64, 128, 2, 2, 4, k_unroll=1, left_in_registers=False, lds_mode="swizzle"),
    (256, 5120, 17408): NvFp4GemmConfig(128, 64, 128, 2, 2, 4, k_unroll=1, left_in_registers=False, lds_mode="swizzle"),
    (256, 17408, 5120): NvFp4GemmConfig(128, 64, 128, 2, 2, 4, k_unroll=1, left_in_registers=False, lds_mode="swizzle"),
    (384, 5120, 17408): NvFp4GemmConfig(128, 64, 128, 2, 2, 4, k_unroll=1, left_in_registers=False, lds_mode="swizzle"),
    (384, 17408, 5120): NvFp4GemmConfig(128, 64, 128, 2, 2, 4, k_unroll=1, left_in_registers=False, lds_mode="swizzle"),
    (512, 5120, 17408): NvFp4GemmConfig(128, 64, 128, 2, 2, 4, k_unroll=1, left_in_registers=False, lds_mode="swizzle"),
    (512, 17408, 5120): NvFp4GemmConfig(128, 64, 128, 2, 2, 4, k_unroll=1, left_in_registers=False, lds_mode="swizzle"),
    (1024, 5120, 17408): NvFp4GemmConfig(128, 64, 128, 2, 2, 4, k_unroll=1, left_in_registers=False, lds_mode="swizzle"),
    (1024, 17408, 5120): NvFp4GemmConfig(128, 128, 64, 2, 2, 16, k_unroll=1, left_in_registers=False),
    (2048, 5120, 17408): NvFp4GemmConfig(128, 64, 128, 2, 2, 4, k_unroll=1, left_in_registers=False, lds_mode="swizzle"),
    (2048, 17408, 5120): NvFp4GemmConfig(128, 128, 64, 2, 2, 2, k_unroll=1, left_in_registers=False),
    (4096, 5120, 17408): NvFp4GemmConfig(128, 64, 128, 2, 2, 4, k_unroll=1, left_in_registers=False, lds_mode="swizzle"),
    (4096, 17408, 5120): NvFp4GemmConfig(128, 128, 64, 2, 2, 1, k_unroll=1, left_in_registers=False),
    (8192, 5120, 17408): NvFp4GemmConfig(128, 64, 128, 2, 2, 4, k_unroll=1, left_in_registers=False, lds_mode="swizzle"),
    (8192, 17408, 5120): NvFp4GemmConfig(128, 128, 64, 2, 2, 1, k_unroll=1, left_in_registers=False),
}
# The last four rows reuse a 16-row WMMA tile on the same stream.
SINGLE_LAUNCH_PRESETS = {
    (8196, 17408, 5120): replace(PRESETS[8192, 17408, 5120], traversal_group_m=2),
    (8196, 5120, 17408): NvFp4GemmConfig(128, 128, 64, 2, 2, 16, k_unroll=1, left_in_registers=False),
}
PRESETS.update({
    (8196, n, k): NvFp4RowSplitConfig(8192, PRESETS[8192, n, k], PRESETS[16, n, k])
    for _, n, k in SINGLE_LAUNCH_PRESETS
})
# END R9700 PRESETS
# fmt: on


def default_config(m, n, k, device):
    props = torch.cuda.get_device_properties(device)
    if props.gcnArchName.split(":")[0] == "gfx1201" and (m, n, k) in PRESETS:
        return PRESETS[m, n, k]
    return (
        select_config(m, n, k, props.multi_processor_count, fp8_aligned=True)
        or NvFp4GemmConfig()
    )


def _validate_schedule(config):
    if not isinstance(config, NvFp4GemmConfig):
        raise TypeError("Expected NvFp4GemmConfig")
    if (
        min(
            config.group_tile_m,
            config.group_tile_n,
            config.stage_k,
            config.waves_per_group_m,
            config.waves_per_group_n,
            config.wave_groups_m,
            config.wave_groups_n,
            config.k_unroll,
            config.split_k,
            config.workgroup_split_k,
            config.traversal_group_m,
        )
        < 1
        or config.group_tile_m % (16 * config.waves_per_group_m)
        or config.group_tile_n % (16 * config.waves_per_group_n)
        or config.stage_k % GROUP_K
        or config.lds_mode
        not in (
            "baseline",
            "padding",
            "padding_swizzle",
            "swizzle",
            "pad16",
            "swizzle_a",
            "swizzle_b",
            "lanes",
        )
        or config.group_threads
        * config.wave_groups_m
        * config.wave_groups_n
        * config.workgroup_split_k
        > 1024
    ):
        raise ValueError("Invalid WMMA tile, wave geometry or staging configuration")
    if not config.left_in_registers and (
        config.group_threads % (config.stage_k // 8)
        or (config.group_tile_m * config.stage_k) % (8 * config.group_threads)
    ):
        raise ValueError("Cooperative A copies must partition the stage evenly")
    if type(config.lds_buffers) is not int or config.lds_buffers not in (1, 2):
        raise ValueError("lds_buffers must be 1 or 2")
    if config.lds_mode == "lanes" and config.stage_k != 64:
        raise ValueError("The paired lane exchange requires a K64 stage")
    if config.lds_mode in (
        "swizzle",
        "swizzle_a",
        "swizzle_b",
    ) and config.stage_k not in (32, 64, 128):
        raise ValueError("swizzle requires a K32, K64 or K128 stage")
    if _lds_bytes(config) > 65536:
        raise ValueError("Staged operands and reductions exceed the LDS budget")


def _lds_bytes(config):
    """FP8 operands, group scales, optional palette and FP32 local reduction."""
    width = config.stage_k
    rows, cols = config.group_tile_m, config.group_tile_n
    groups = config.wave_groups_m * config.wave_groups_n * config.workgroup_split_k
    stage = 0
    if not config.left_in_registers:
        stage += rows * _lds_rows(rows, width, config.lds_mode, False)[2]
    if not config.right_in_registers:
        stage += cols * (_lds_rows(cols, width, config.lds_mode, True)[2] + width // 16)
    partials = 4 * rows * cols if config.workgroup_split_k > 1 else 0
    return groups * (config.lds_buffers * stage + partials) + 1024 * int(
        config.palette_in_lds
    )


def matmul_nvfp4_repacked(a, weights, *, config=None, out=None):
    """Compute BF16 A @ W.T, optionally scheduling a short row tail separately."""
    if (
        a.ndim != 2
        or not a.is_cuda
        or a.dtype != torch.float8_e4m3fn
        or not a.is_contiguous()
        or a.storage_offset() % 8
    ):
        raise ValueError("expected aligned contiguous E4M3FN activations on ROCm")
    m, k = a.shape
    n = weights.channels
    if not torch.cuda.get_device_properties(a.device).gcnArchName.startswith("gfx12"):
        raise ValueError("This kernel uses RDNA 4 FP8 WMMA")
    if min(n, k) <= 0 or k % 16 or k != weights.k or weights.packed.device != a.device:
        raise ValueError("expected compatible prepared weights")
    panel_grid = (cdiv(n, TILE_N), cdiv(k, TILE_K), TILE_N)
    for name, tensor, dtype, shape in (
        ("weight panels", weights.packed, torch.uint8, (*panel_grid, 32)),
        ("scale panels", weights.scales, torch.uint8, (*panel_grid, 4)),
        ("multiplier", weights.multiplier, torch.float32, (1,)),
    ):
        _check_tensor(name, tensor, dtype, len(shape), a.device)
        if tensor.shape != shape:
            raise ValueError(f"Expected {name} with shape {shape}")
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    _check_tensor("out", out, torch.bfloat16, 2, a.device)
    if out.shape != (m, n):
        raise ValueError("wrong output shape")
    if not m:
        return out
    config = default_config(m, n, k, a.device) if config is None else config

    if isinstance(config, NvFp4RowSplitConfig):
        cut = config.split_row
        if type(cut) is not int or not 0 < cut < m:
            raise ValueError("Row split must be inside the matrix")
        # Validate both schedules before either launch can write to out.
        _validate_schedule(config.bulk)
        _validate_schedule(config.tail)
        with torch.cuda.device(a.device):
            packed_wmma(
                a[:cut],
                weights.packed,
                weights.scales,
                weights.multiplier,
                out[:cut],
                config.bulk,
            )
            packed_wmma(
                a[cut:],
                weights.packed,
                weights.scales,
                weights.multiplier,
                out[cut:],
                config.tail,
            )
    else:
        _validate_schedule(config)
        with torch.cuda.device(a.device):
            packed_wmma(
                a, weights.packed, weights.scales, weights.multiplier, out, config
            )
    return out


def _join_codes(low, high):
    mask = 0xF0F0F0F0 if isinstance(high, int) else fx.Uint32(0xF0F0F0F0)
    high = high & mask
    merged = (low & 0x0F0F0F0F) | high
    return merged


@flyc.kernel
def _repack_impl(
    packed: fx.Tensor,
    scales: fx.Tensor,
    weights_out: fx.Tensor,
    scales_out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
):
    # One block writes the 256 K16 groups of a complete 64 x 64 panel.
    pn, pk = fx.block_idx.y, fx.block_idx.x
    local_row, local_group = fx.thread_idx.x // 4, fx.thread_idx.x % 4
    row = pn * 64 + local_row
    group = pk * 4 + local_group
    source = fx.make_view(fx.get_iter(packed), fx.make_layout((n, k // 2), (k // 2, 1)))
    factors = fx.make_view(
        fx.get_iter(scales), fx.make_layout((n, k // 16), (k // 16, 1))
    )
    inputs = fx.flat_divide(source, (1, 8))
    groups = fx.flat_divide(factors, (1, 1))
    nt, kt = fx.ceildiv(n, 64).value, fx.ceildiv(k, 64).value
    weights_out = fx.make_view(
        fx.get_iter(weights_out),
        fx.make_layout((nt, kt, 64, 32), (kt * 2048, 2048, 32, 1)),
    )
    scales_out = fx.make_view(
        fx.get_iter(scales_out), fx.make_layout((nt, kt, 64, 4), (kt * 256, 256, 4, 1))
    )
    block = fx.slice(weights_out, (pn, pk, None, None))
    block_scales = fx.slice(scales_out, (pn, pk, None, None))
    dst = fx.slice(fx.flat_divide(block, (1, 8)), (0, None, local_row, local_group))
    dst_scale = fx.slice(
        fx.flat_divide(block_scales, (1, 1)), (0, None, local_row, local_group)
    )
    codes = fx.make_rmem_tensor(8, fx.Uint8)
    scale = fx.make_rmem_tensor(1, fx.Uint8)
    codes.fill(0)
    scale.fill(0)
    copy8 = fx.make_copy_atom(fx.UniversalCopy(8), fx.Uint8)
    copy64 = fx.make_copy_atom(fx.UniversalCopy(64), fx.Uint8)
    if (row < n) & (group < k // 16):
        fx.copy(copy64, fx.slice(inputs, (0, None, row, group)), codes)
        fx.copy(copy8, fx.slice(groups, (0, None, row, group)), scale)
    words = codes.load().bitcast(fx.Uint32)
    result = fx.make_rmem_tensor(2, fx.Uint32)
    for i in fx.range_constexpr(2):
        word = fx.Uint32(words[i])
        low = fx.Uint32(fx.rocdl.perm_b32(word >> 4, word, fx.Uint32(0x05010400)))
        high = fx.Uint32(fx.rocdl.perm_b32(word, word << 4, fx.Uint32(0x07030602)))
        result[i] = _join_codes(low, high)
    panel_bytes = fx.make_rmem_tensor(8, fx.Uint8)
    panel_bytes.store(result.load().bitcast(fx.Uint8))
    fx.copy(copy64, panel_bytes, dst)
    fx.copy(copy8, scale, dst_scale)


@flyc.jit
def _launch_repack(
    packed,
    scales,
    weights_out,
    scales_out,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
):
    _repack_impl(packed, scales, weights_out, scales_out, n, k).launch(
        grid=(fx.ceildiv(k, 64).value, fx.ceildiv(n, 64).value, 1),
        block=(256, 1, 1),
        stream=stream,
    )


def _reference(a, packed, scales, factor):
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    codes = torch.stack((packed % 16, packed // 16), -1).flatten(1).long()
    w = torch.cat((levels, -levels))[codes]
    w *= scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
    return ((a.float() @ w.T) * factor).bfloat16()


def _check_layouts():
    for is_b, expected_rows in (
        (True, [0, 1, 4, 5, 2, 3, 6, 7]),
        (False, [0, 4, 2, 6, 1, 5, 3, 7]),
    ):
        shape, strides, pitch = _lds_rows(32, 32, "swizzle", is_b)
        assert shape == (2, 2, 2, 4) and pitch == 40
        for row in range(32):
            bits = (row & 1, row >> 1 & 1, row >> 2 & 1, row >> 3)
            offset = sum(i * stride for i, stride in zip(bits, strides, strict=True))
            assert offset == (row // 8 * 8 + expected_rows[row % 8]) * pitch

    for width in (64, 128):
        bits = _chunk_bits(width)
        assert (8 << bits) == width
        mask = (1 << bits) - 1
        # Check the K8 starts for the sixteen rows in an FP8 WMMA fragment.
        for col in range(0, width, 8):
            starts = [r * width + col for r in range(16)]
            swizzled = [x ^ (((x >> 7) & mask) << 3) for x in starts]
            assert len({x % 128 for x in swizzled}) == 16
            if width == 64 and col == 16:
                assert swizzled[6] == 392
                assert 32 * width + swizzled[6] == 2440


def solve():
    _check_layouts()
    # K272 leaves a K16 tail for all three depths. Both slots are exercised.
    m, n, k = 32, 64, 272
    generator = torch.Generator().manual_seed(23)
    a = (torch.randint(-4, 5, (m, k), generator=generator).float() / 2).to(
        torch.float8_e4m3fn
    )
    packed = torch.randint(256, (n, k // 2), generator=generator, dtype=torch.uint8)
    scales = torch.randint(40, 68, (n, k // 16), generator=generator, dtype=torch.uint8)
    multiplier = torch.tensor([0.5])
    expected = _reference(a, packed, scales, multiplier)
    weights = repack_nvfp4_weights(packed.cuda(), scales.cuda(), multiplier.cuda())
    x = a.cuda()
    cfg = NvFp4GemmConfig(32, 64, 64, 2, 2, left_in_registers=False, lds_buffers=2)
    assert _lds_bytes(cfg) == 14336
    compact = replace(cfg, lds_mode="swizzle")
    assert _lds_bytes(compact) == 12800
    tests = [
        replace(cfg, stage_k=width, lds_mode=mode)
        for width in (32, 64, 128)
        for mode in (
            "baseline",
            "padding",
            "padding_swizzle",
            "pad16",
            "swizzle",
            "swizzle_a",
            "swizzle_b",
        )
    ]
    tests.extend(
        [
            replace(compact, k_unroll=1, left_in_registers=True),
            replace(compact, right_in_registers=True, lds_buffers=1),
            replace(compact, split_k=2, workgroup_split_k=2, lds_buffers=1),
            replace(compact, wave_groups_n=2, lds_buffers=1),
        ]
    )
    guard = torch.full((m + 2, n), -77.0, device="cuda", dtype=torch.bfloat16)
    out = guard[1:-1]
    for schedule in tests:
        out.fill_(float("nan"))
        result = matmul_nvfp4_repacked(x, weights, config=schedule, out=out)
        assert result is out and (guard[[0, -1]] == -77).all()
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    # A full K64 stage enables paired loads and the lane exchange.
    aligned = (packed[:, :128].contiguous(), scales[:, :16].contiguous(), multiplier)
    weights = repack_nvfp4_weights(*(v.cuda() for v in aligned))
    result = matmul_nvfp4_repacked(
        x[:, :256].contiguous(), weights, config=replace(cfg, lds_mode="lanes"), out=out
    )
    torch.testing.assert_close(
        result.cpu(), _reference(a[:, :256], *aligned), rtol=0, atol=0
    )
    assert (guard[[0, -1]] == -77).all()
    return "K64 A[6,16] lands at byte 392 in slot 0 and byte 2440 in slot 1."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
