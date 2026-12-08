"""Multiply BF16 by reusable NVFP4 weights with a fixed or runtime scale."""

import ctypes
import json
import math
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, scf

NV_BLOCK_K = 16
TRACE_SHAPE = (2, 2, 32)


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


def _staging_threads(tile_n, threads):
    # TODO 3. Count the eight-channel words across one row of the B tile.
    channel_threads = None
    if channel_threads is None:
        raise NotImplementedError("Fill in channel_threads.")
    k_threads = threads // channel_threads
    return k_threads, channel_threads


def _b_lds_row_layout(rows, width, mode):
    """Return the row shape, element strides, and physical pitch for B in LDS."""
    row_pitch = width + (0 if mode == "baseline" else 8)
    if mode == "padding_swizzle":
        row_strides = (4 * row_pitch, 2 * row_pitch, row_pitch, 8 * row_pitch)
        return (2, 2, 2, rows // 8), row_strides, row_pitch
    return rows, row_pitch, row_pitch


@dataclass(frozen=True)
class Config:
    group_tile_m: int = 16
    group_tile_n: int = 64
    stage_k: int = 64
    waves_per_group_m: int = 1
    waves_per_group_n: int = 2
    traversal_group_m: int = 1
    split_k: int = 4
    wave_groups_m: int = 1
    wave_groups_n: int = 1
    k_unroll: int = 8
    right_cache_modifier: int = 2
    left_cache_modifier: int = 0
    left_in_registers: bool = True
    right_in_registers: bool = False
    b_lds_mode: str = "baseline"

    def __post_init__(self):
        if self.b_lds_mode not in ("baseline", "padding", "padding_swizzle"):
            raise ValueError("b_lds_mode must be baseline, padding or padding_swizzle")

    @property
    def b_lds_row_layout(self):
        return _b_lds_row_layout(self.stage_k, self.group_tile_n, self.b_lds_mode)

    @property
    def name(self):
        return (
            f"nvfp4_tile{self.group_tile_m}x{self.group_tile_n}_stagek{self.stage_k}"
            f"_waves{self.waves_per_group_m}x{self.waves_per_group_n}_groups{self.wave_groups_m}x{self.wave_groups_n}"
            f"_traversalm{self.traversal_group_m}_splitk{self.split_k}"
            f"_u{self.k_unroll}_ac{self.left_cache_modifier}_bc{self.right_cache_modifier}_ar{int(self.left_in_registers)}"
            + ("_br1" if self.right_in_registers else f"_lds_{self.b_lds_mode}")
        )

    @property
    def wave_groups(self):
        return self.wave_groups_m * self.wave_groups_n

    @property
    def compute_threads(self):
        return 32 * self.waves_per_group_m * self.waves_per_group_n

    @property
    def threads(self):
        return self.compute_threads * self.wave_groups

    @property
    def accumulator_values(self):
        return (
            8
            * (self.group_tile_m // (16 * self.waves_per_group_m))
            * (self.group_tile_n // (16 * self.waves_per_group_n))
        )

    @property
    def lds_bytes(self):
        left_values = (
            0 if self.left_in_registers else self.group_tile_m * (self.stage_k + 8)
        )
        right_values = 0
        if not self.right_in_registers:
            _, _, row_pitch = self.b_lds_row_layout
            right_values = self.stage_k * row_pitch
        return 2 * self.wave_groups * (left_values + right_values)


class TiledConfig(Config):
    """Fixed-scale tiled weights stage K-contiguous channel rows."""

    @property
    def b_lds_row_layout(self):
        return _b_lds_row_layout(self.group_tile_n, self.stage_k, self.b_lds_mode)

    @property
    def lds_bytes(self):
        left_values = (
            0 if self.left_in_registers else self.group_tile_m * (self.stage_k + 8)
        )
        right_values = 0
        if not self.right_in_registers:
            _, _, row_pitch = self.b_lds_row_layout
            right_values = self.group_tile_n * row_pitch
        return 2 * self.wave_groups * (left_values + right_values)


def validate_config(config, shape=(16, 1024, 8192)):
    bm, bn, bk = config.group_tile_m, config.group_tile_n, config.stage_k
    if any(value <= 0 for value in (bm, bn, bk)):
        raise ValueError("Group tile dimensions and stage_k must be positive")
    if len(shape) != 3 or any(value <= 0 for value in shape):
        raise ValueError("Shape must contain positive M,N,K")
    if shape[2] % NV_BLOCK_K:
        raise ValueError("K must be divisible by 16")
    if config.split_k not in (1, 2, 4):
        raise ValueError("split_k must be 1, 2, or 4")
    if (
        config.waves_per_group_m < 1
        or config.waves_per_group_n < 1
        or config.threads not in (32, 64, 128, 256)
    ):
        raise ValueError("Use one, two, four, or eight wave32 waves per block")
    if (
        bm % (16 * config.waves_per_group_m)
        or bn % (16 * config.waves_per_group_n)
        or bk % 16
    ):
        raise ValueError(
            "Group tile and stage_k must contain whole WMMA tiles and K fragments"
        )
    if any(
        value not in (1, 2) for value in (config.wave_groups_m, config.wave_groups_n)
    ):
        raise ValueError("Each wave-group dimension must be 1 or 2")
    if config.wave_groups > 1 and config.compute_threads != 32:
        raise ValueError("Independent groups each contain exactly one wave32")
    if config.k_unroll not in (1, 2, 4, 8, 16):
        raise ValueError("k_unroll must be 1, 2, 4, 8, or 16")
    if config.right_cache_modifier not in range(
        8
    ) or config.left_cache_modifier not in range(8):
        raise ValueError("gfx11 cache modifiers must fit three bits")
    staging_tiles = []
    if not config.left_in_registers:
        staging_tiles.append((bm, bk))
    if not config.right_in_registers:
        staging_tiles.append((bk, bn))
    for rows, columns in staging_tiles:
        chunks = columns // 8
        if (
            columns % 8
            or chunks > config.compute_threads
            or config.compute_threads % chunks
        ):
            raise ValueError("Copy geometry must distribute aligned eight-BF16 chunks")
        if rows % (config.compute_threads // chunks):
            raise ValueError(
                "Every cooperative staging thread must own complete chunks"
            )
    if config.traversal_group_m < 1:
        raise ValueError("traversal_group_m must be positive")
    if config.lds_bytes > 65536:
        raise ValueError("LDS allocation exceeds this lesson's 64 KiB limit")
    return config


# Measured gfx1151 schedules from tuned-gfx1151.json.
_TUNED_CONFIGS = {
    (1, 5120, 17408): Config(
        group_tile_n=128, waves_per_group_n=4, split_k=2, k_unroll=2
    ),
    (16, 5120, 17408): Config(
        group_tile_n=128,
        waves_per_group_n=4,
        split_k=2,
        k_unroll=2,
        b_lds_mode="padding_swizzle",
    ),
    (32, 5120, 17408): Config(
        group_tile_m=64,
        stage_k=32,
        waves_per_group_m=2,
        waves_per_group_n=1,
        split_k=2,
        k_unroll=2,
    ),
    (64, 5120, 17408): Config(
        group_tile_m=64,
        stage_k=32,
        waves_per_group_m=2,
        waves_per_group_n=1,
        split_k=2,
        k_unroll=2,
    ),
    (128, 5120, 17408): Config(
        group_tile_m=128,
        group_tile_n=128,
        waves_per_group_n=4,
        split_k=1,
        k_unroll=1,
        left_in_registers=False,
        b_lds_mode="padding_swizzle",
    ),
    (256, 5120, 17408): Config(
        group_tile_m=256,
        group_tile_n=128,
        waves_per_group_m=2,
        waves_per_group_n=4,
        split_k=1,
        k_unroll=1,
        left_in_registers=False,
        b_lds_mode="padding",
    ),
    (512, 5120, 17408): Config(
        group_tile_m=256,
        group_tile_n=128,
        stage_k=32,
        waves_per_group_m=2,
        waves_per_group_n=4,
        split_k=1,
        k_unroll=1,
        left_in_registers=False,
    ),
    (1, 17408, 5120): Config(
        group_tile_n=128,
        waves_per_group_n=4,
        split_k=2,
        k_unroll=2,
        b_lds_mode="padding",
    ),
    (16, 17408, 5120): Config(
        group_tile_n=128,
        waves_per_group_n=4,
        split_k=2,
        k_unroll=2,
        b_lds_mode="padding",
    ),
    (32, 17408, 5120): Config(
        group_tile_m=32,
        stage_k=32,
        waves_per_group_m=2,
        waves_per_group_n=1,
        k_unroll=2,
        b_lds_mode="padding",
    ),
    (64, 17408, 5120): Config(
        group_tile_m=64,
        stage_k=32,
        waves_per_group_m=2,
        waves_per_group_n=1,
        k_unroll=2,
        b_lds_mode="padding",
    ),
    (128, 17408, 5120): Config(
        group_tile_m=128,
        group_tile_n=128,
        waves_per_group_n=4,
        split_k=1,
        k_unroll=1,
        left_in_registers=False,
        b_lds_mode="padding_swizzle",
    ),
    (256, 17408, 5120): Config(
        group_tile_m=256,
        group_tile_n=128,
        stage_k=32,
        waves_per_group_m=2,
        waves_per_group_n=4,
        split_k=1,
        k_unroll=1,
        left_in_registers=False,
    ),
}

# Measured gfx1151 schedules from tuned-fixed-scale-gfx1151.json.
_TUNED_FIXED_SCALE_CONFIGS = {
    (1, 5120, 17408): TiledConfig(split_k=2, k_unroll=2, b_lds_mode="padding_swizzle"),
    (16, 5120, 17408): TiledConfig(
        group_tile_n=32,
        stage_k=128,
        waves_per_group_n=1,
        k_unroll=2,
        right_cache_modifier=0,
        b_lds_mode="padding",
    ),
    (32, 5120, 17408): TiledConfig(
        group_tile_m=32, waves_per_group_n=4, k_unroll=2, b_lds_mode="padding"
    ),
    (64, 5120, 17408): TiledConfig(
        group_tile_m=64,
        stage_k=32,
        waves_per_group_m=2,
        waves_per_group_n=1,
        k_unroll=2,
        b_lds_mode="padding",
    ),
    (128, 5120, 17408): TiledConfig(
        group_tile_m=128,
        group_tile_n=128,
        waves_per_group_m=2,
        split_k=1,
        k_unroll=1,
        right_cache_modifier=0,
        left_in_registers=False,
        b_lds_mode="padding",
    ),
    (256, 5120, 17408): TiledConfig(
        group_tile_m=256,
        group_tile_n=128,
        waves_per_group_m=4,
        split_k=1,
        k_unroll=1,
        left_in_registers=False,
        b_lds_mode="padding",
    ),
    (512, 5120, 17408): TiledConfig(
        group_tile_m=256,
        group_tile_n=128,
        waves_per_group_m=4,
        split_k=1,
        k_unroll=2,
        left_in_registers=False,
        b_lds_mode="padding",
    ),
    (1, 17408, 5120): TiledConfig(split_k=1, k_unroll=2, b_lds_mode="padding"),
    (16, 17408, 5120): TiledConfig(
        split_k=1, k_unroll=2, right_cache_modifier=0, b_lds_mode="padding"
    ),
    (32, 17408, 5120): TiledConfig(
        group_tile_m=32, waves_per_group_n=4, k_unroll=2, b_lds_mode="padding"
    ),
    (64, 17408, 5120): TiledConfig(group_tile_m=64, stage_k=32, split_k=1, k_unroll=2),
    (128, 17408, 5120): TiledConfig(
        group_tile_m=128,
        group_tile_n=256,
        waves_per_group_m=2,
        waves_per_group_n=4,
        split_k=1,
        k_unroll=1,
        left_in_registers=False,
        b_lds_mode="padding",
    ),
    (256, 17408, 5120): TiledConfig(
        group_tile_m=256,
        waves_per_group_m=2,
        split_k=1,
        k_unroll=1,
        left_in_registers=False,
        b_lds_mode="padding",
    ),
}


@lru_cache(maxsize=2)
def _tuned_configs(fixed_scale):
    # The retuning tool can install a newer schedule table alongside this file.
    filename = "tuned-fixed-scale-gfx1151.json" if fixed_scale else "tuned-gfx1151.json"
    try:
        rows = json.loads(Path(__file__).with_name(filename).read_text())
    except FileNotFoundError:
        return _TUNED_FIXED_SCALE_CONFIGS if fixed_scale else _TUNED_CONFIGS
    cls = TiledConfig if fixed_scale else Config
    return {
        tuple(map(int, shape.split(","))): cls(**row) for shape, row in rows.items()
    }


def default_config(shape, *, arch="gfx1151", fixed_scale=False):
    cls = TiledConfig if fixed_scale else Config
    if arch == "gfx1151":
        m, n, k = shape
        bucket = 1 if m == 1 else max(16, 1 << (m - 1).bit_length())
        entry = _tuned_configs(fixed_scale).get((bucket, n, k))
        if entry is not None:
            return entry
    return cls()


def _copy_valid_columns(atom, source, destination, coordinates, extent, width):
    """Guard the contiguous axis with one predicate per copy atom."""
    values = fx.size(coordinates.shape[0]).to_py_value()
    rest_rows = fx.size(coordinates.shape[1]).to_py_value()
    rest_columns = fx.size(coordinates.shape[2]).to_py_value()
    atoms = values // width
    # The leading value mode has one boolean per vector, not per BF16.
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
    b_lds_row_layout,
    FIXED_SCALE,
):
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N

    @fx.struct
    class ASharedStorage:
        a: fx.Array[fx.BFloat16, WAVE_GROUPS * GROUP_TILE_M * (STAGE_K + 8), 16]

    if fx.const_expr(not RIGHT_IN_REGISTERS):
        row_shape, row_strides, row_pitch = b_lds_row_layout
        b_group_size = row_pitch * (GROUP_TILE_N if FIXED_SCALE else STAGE_K)

        @fx.struct
        class BSharedStorage:
            b: fx.Array[fx.BFloat16, WAVE_GROUPS * b_group_size, 16]

        @fx.struct
        class BothSharedStorage:
            a: fx.Array[fx.BFloat16, WAVE_GROUPS * GROUP_TILE_M * (STAGE_K + 8), 16]
            b: fx.Array[fx.BFloat16, WAVE_GROUPS * b_group_size, 16]

    if fx.const_expr(not LEFT_IN_REGISTERS and not RIGHT_IN_REGISTERS):
        lds = fx.SharedAllocator().allocate(BothSharedStorage).peek()
    elif fx.const_expr(not LEFT_IN_REGISTERS):
        lds = fx.SharedAllocator().allocate(ASharedStorage).peek()
    elif fx.const_expr(not RIGHT_IN_REGISTERS):
        lds = fx.SharedAllocator().allocate(BSharedStorage).peek()

    a_group_staging_view = a_group_global_view
    if fx.const_expr(not LEFT_IN_REGISTERS):
        a_lds_all = lds.a.view(
            fx.make_layout(
                (WAVE_GROUPS_M, WAVE_GROUPS_N, GROUP_TILE_M, STAGE_K),
                (
                    WAVE_GROUPS_N * GROUP_TILE_M * (STAGE_K + 8),
                    GROUP_TILE_M * (STAGE_K + 8),
                    STAGE_K + 8,
                    1,
                ),
            )
        )
        a_group_staging_view = fx.slice(a_lds_all, (group_row, group_col, None, None))
    b_group_staging_view = None
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        # B is viewed in logical (N,K) order in both physical layouts.
        if fx.const_expr(FIXED_SCALE):
            b_lds_all = lds.b.view(
                fx.make_layout(
                    (WAVE_GROUPS_M, WAVE_GROUPS_N, row_shape, STAGE_K),
                    (WAVE_GROUPS_N * b_group_size, b_group_size, row_strides, 1),
                )
            )
        else:
            b_lds_all = lds.b.view(
                fx.make_layout(
                    (WAVE_GROUPS_M, WAVE_GROUPS_N, GROUP_TILE_N, row_shape),
                    (WAVE_GROUPS_N * b_group_size, b_group_size, 1, row_strides),
                )
            )
        # Slice both group axes to select this group's disjoint B tile.
        b_group_staging_view = fx.slice(b_lds_all, (group_row, group_col, None, None))
    return a_group_staging_view, b_group_staging_view


def _decode_e4m3_scale(b_scale_byte):
    """Decode E4M3FN scale bits into FP32, including subnormals and NaN."""
    magnitude = (b_scale_byte & 127).to(fx.Uint32)
    normal_bits = fx.Uint32(0x3C000000) + (magnitude << 20)
    subnormal = (magnitude & 7).to(fx.Float32) * (2.0**-9)
    bits = (magnitude < 8).select(subnormal.bitcast(fx.Uint32), normal_bits)
    sign = (b_scale_byte.to(fx.Uint32) & 128) << 24
    bits = (magnitude == 127).select(fx.Uint32(0x7FC00000), bits | sign)
    return bits.bitcast(fx.Float32)


def _lookup_e2m1_magnitudes(b_packed_word):
    # Each byte holds bits 29:22 of the unscaled FP32 magnitude.
    low, high = fx.Uint32(0xFFFEFC00), fx.Uint32(0x03020100)
    even_codes = b_packed_word & 0x07070707
    odd_codes = (b_packed_word >> 4) & 0x07070707
    return (
        fx.Uint32(fx.rocdl.perm_b32(high, low, even_codes)),
        fx.Uint32(fx.rocdl.perm_b32(high, low, odd_codes)),
    )


def _decode_e2m1_lookup(code, magnitude_byte):
    # The byte supplies FP32 bits 29:22. Code bits 3 and 2 supply the
    # sign and the top exponent bit, respectively.
    bits = (magnitude_byte.to(fx.Uint32) << 22) | ((code & 12) << 28)
    return bits.bitcast(fx.Float32)


def _lookup_weight(word, even_magnitudes, odd_magnitudes, value_id):
    code = (word >> (value_id * 4)) & 15
    magnitudes = even_magnitudes if value_id % 2 == 0 else odd_magnitudes
    magnitude_byte = (magnitudes >> (8 * (value_id // 2))) & 255
    return _decode_e2m1_lookup(code, magnitude_byte)


@flyc.kernel
def _matmul_nvfp4_repacked(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    b_tensor_scale: fx.Tensor,
    c: fx.Tensor,
    partials,
    counters,
    m: fx.Constexpr,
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
    B_LDS_MODE: fx.Constexpr,
    SCALE_IS_DIVISOR: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
):
    MMA_M, MMA_N, MMA_K = 16, 16, 16
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    wave_group = fx.thread_idx.x // THREADS_PER_GROUP
    thread_id_in_wave_group = fx.thread_idx.x % THREADS_PER_GROUP
    lds_address_spaces = ir.ArrayAttr.get(
        [ir.Attribute.parse("#gpu.address_space<workgroup>")]
    )
    barrier_scope = (
        gpu.BarrierScope.Subgroup if WAVE_GROUPS > 1 else gpu.BarrierScope.Workgroup
    )

    def lds_barrier():
        # LDS-only ordering; global split-K publication keeps its agent atomics.
        if fx.const_expr(not LEFT_IN_REGISTERS or not RIGHT_IN_REGISTERS):
            fx.barrier(address_spaces=lds_address_spaces, scope=barrier_scope)

    # The prepared tensor rank selects the packing format at compile time.
    FIXED_SCALE = b_packed.shape.rank == 4

    # 1. Bound the physical buffers. Whole rows past M or K land beyond them.
    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    SCALE_ROWS = k // NV_BLOCK_K
    b_packed_buffer = fx.rocdl.make_buffer_tensor(b_packed, max_size=False)
    b_scale_buffer = fx.rocdl.make_buffer_tensor(b_scales, max_size=False)
    if fx.const_expr(FIXED_SCALE):
        # A 64-channel × K64 block keeps all 16-weight scale groups contiguous.
        packed_groups = fx.flat_divide(b_packed_buffer, (1, 1, 1, 8))
        scale_groups = fx.flat_divide(b_scale_buffer, (1, 1, 1, 1))
        group_packed_copy = fx.make_copy_atom(
            fx.rocdl.BufferCopy64b(RIGHT_CACHE_MODIFIER),
            fx.Uint8,
        )
        group_scale_copy = fx.make_copy_atom(
            fx.rocdl.BufferCopy8b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
    else:
        padded_n = fx.ceildiv(n, 8).value * 8
        weights_kn = fx.make_view(
            fx.get_iter(b_packed_buffer),
            fx.make_layout((k, padded_n // 2), (padded_n // 2, 1)),
        )
        scales_gn = fx.make_view(
            fx.get_iter(b_scale_buffer),
            fx.make_layout((SCALE_ROWS, padded_n), (padded_n, 1)),
        )
        packed_words = fx.flat_divide(weights_kn, (1, 4))
        scale_words = fx.flat_divide(scales_gn, (1, 8))
        packed_copy = fx.make_copy_atom(
            fx.rocdl.BufferCopy32b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
        scale_copy = fx.make_copy_atom(
            fx.rocdl.BufferCopy64b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
        if fx.const_expr(RIGHT_IN_REGISTERS):
            packed_pairs = fx.flat_divide(weights_kn, (1, 1))
            channel_scales = fx.flat_divide(scales_gn, (1, 1))
            byte_copy = fx.make_copy_atom(
                fx.rocdl.BufferCopy8b(RIGHT_CACHE_MODIFIER), fx.Uint8
            )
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
    HAS_EMPTY_K_STAGES = REAL_K_STAGES % SPLIT_K != 0
    HAS_K_TAIL = k % STAGE_K != 0
    HAS_N_TAIL = n % BLOCK_N != 0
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
    blocks_m = fx.size(c_block_tiles.shape[2]).to_py_value()
    blocks_n = fx.size(c_block_tiles.shape[3]).to_py_value()
    group_m_width = min(GROUP_M, blocks_m)
    # Consecutive splits share an output tile. Decode the output tile ID next.
    output_block_id = fx.block_idx.x // SPLIT_K
    split_id = fx.block_idx.x % SPLIT_K
    full_m_groups, tail_rows = divmod(blocks_m, group_m_width)
    full_rows = full_m_groups * group_m_width
    full_tile_count = full_rows * blocks_n

    # Five tile rows, two columns and group width three give full tile IDs
    # 0–5 and tail tile IDs 6–9. Tail-local IDs 0–3 cover rows 3–4.
    block_row = fx.Int32(0)
    block_col = fx.Int32(0)
    if tail_rows > 0 and output_block_id >= full_tile_count:
        tail_layout = fx.make_ordered_layout((tail_rows, blocks_n), (0, 1))
        tail_coords = fx.idx2crd(output_block_id - full_tile_count, tail_layout)
        block_row = full_rows + fx.get_scalar(tail_coords[0])
        block_col = fx.Int32(fx.get_scalar(tail_coords[1]))
    else:
        full_layout = fx.make_ordered_layout(
            (group_m_width, blocks_n, full_m_groups), (0, 1, 2)
        )
        full_coords = fx.idx2crd(output_block_id, full_layout)
        block_row = fx.get_scalar(full_coords[2]) * group_m_width + fx.get_scalar(
            full_coords[0]
        )
        block_col = fx.Int32(fx.get_scalar(full_coords[1]))

    # Select the complete block output, then this group's output tile.
    c_block_view = fx.slice(c_block_tiles, (None, None, block_row, block_col))
    c_group_tiles = fx.flat_divide(c_block_view, (GROUP_TILE_M, GROUP_TILE_N))
    c_group_view = fx.slice(c_group_tiles, (None, None, group_row, group_col))

    # Workspace IDs name group output tiles independently of launch order.
    output_group_layout = fx.make_layout(
        (blocks_m * WAVE_GROUPS_M, blocks_n * WAVE_GROUPS_N),
        (blocks_n * WAVE_GROUPS_N, 1),
    )
    output_group_row = block_row * WAVE_GROUPS_M + group_row
    output_group_col = block_col * WAVE_GROUPS_N + group_col
    flat_group_id = fx.get_scalar(
        fx.crd2idx((output_group_row, output_group_col), output_group_layout)
    )

    # A block tiles cover the output rows for one K stage.
    a_block_tiles = fx.flat_divide(a_global_view, (BLOCK_M, STAGE_K))

    mma_atom = fx.make_mma_atom(
        fx.rocdl.WMMA(MMA_M, MMA_N, MMA_K, fx.BFloat16, fx.Float32)
    )
    mma = fx.make_tiled_mma(
        mma_atom, fx.make_layout((WAVES_M, WAVES_N, 1), (1, WAVES_M, 0))
    )
    copy_128b = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    copy_16b = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)

    # The first global A tile supplies the full-stage shape (GROUP_TILE_M, STAGE_K).
    # load_stage selects the actual source using block_row, group_row, and tile_k.
    a_block_model = fx.slice(a_block_tiles, (None, None, 0, 0))
    a_group_models = fx.flat_divide(a_block_model, (GROUP_TILE_M, STAGE_K))
    a_group_global_view = fx.slice(a_group_models, (None, None, 0, 0))

    b_lds_row_layout = ()
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        rows, width = (GROUP_TILE_N, STAGE_K) if FIXED_SCALE else (STAGE_K, GROUP_TILE_N)
        b_lds_row_layout = _b_lds_row_layout(rows, width, B_LDS_MODE)

    # Direct A uses the global shape model and skips LDS allocation for A.
    a_group_staging_view, b_group_staging_view = _create_staging_views(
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
        b_lds_row_layout,
        FIXED_SCALE,
    )

    thread_mma = mma.thr_slice(thread_id_in_wave_group)
    c_accum = thread_mma.make_fragment_C(c_group_view)
    ACCUMULATOR_VALUES = fx.size(c_accum.shape).to_py_value()
    c_accum.fill(0)

    # Copy A from global memory into the staging registers.
    staging_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    a_gmem_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(LEFT_CACHE_MODIFIER), fx.BFloat16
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
        # Cooperatively load contiguous K chunks for the padded A tile in LDS.
        a_staging_thread_layout = fx.make_ordered_layout(
            (THREADS_PER_GROUP // (STAGE_K // 8), STAGE_K // 8),
            (1, 0),
        )
        a_staging_copy_tile, a_staging_copy_tv = fx.make_layout_tv(
            a_staging_thread_layout, staging_value_layout
        )
        a_staging_thread_copy = fx.make_tiled_copy(
            copy_128b, a_staging_copy_tv, a_staging_copy_tile
        ).get_slice(thread_id_in_wave_group)
        a_staging_destination = a_staging_thread_copy.partition_D(a_group_staging_view)
        a_staging_fragment = fx.make_fragment_like(a_staging_destination)
        a_global_thread_copy = fx.make_tiled_copy(
            a_gmem_load, a_staging_copy_tv, a_staging_copy_tile
        ).get_slice(thread_id_in_wave_group)

    a_global_destination = a_global_thread_copy.retile(a_staging_fragment)

    if fx.const_expr(not RIGHT_IN_REGISTERS and FIXED_SCALE):
        # Each lane stages whole scale blocks. Adjacent blocks of one column
        # are consecutive within a packed tile and in the stage's LDS layout.
        REPACKED_K_GROUPS = STAGE_K // NV_BLOCK_K
        REPACKED_GROUPS = GROUP_TILE_N * REPACKED_K_GROUPS
        REPACKED_GROUPS_PER_THREAD = fx.ceildiv(
            REPACKED_GROUPS, THREADS_PER_GROUP
        ).value
        repacked_words = fx.make_rmem_tensor(
            2 * REPACKED_GROUPS_PER_THREAD, fx.Uint32
        )
        repacked_scales = fx.make_rmem_tensor(REPACKED_GROUPS_PER_THREAD, fx.Uint8)

    elif fx.const_expr(not RIGHT_IN_REGISTERS):
        B_K_THREADS, B_N_THREADS = _staging_threads(GROUP_TILE_N, THREADS_PER_GROUP)
        B_ROWS_PER_THREAD = STAGE_K // B_K_THREADS
        b_k_lane = thread_id_in_wave_group // B_N_THREADS
        b_col = thread_id_in_wave_group % B_N_THREADS * 8
        global_col = output_group_col * GROUP_TILE_N + b_col

        # Reuse a scale word for rows this lane owns in the same NVFP4 block.
        if fx.const_expr(STAGE_K == NV_BLOCK_K):
            ROW_SLOTS_PER_SCALE = B_ROWS_PER_THREAD
        elif fx.const_expr(NV_BLOCK_K % B_K_THREADS == 0):
            ROW_SLOTS_PER_SCALE = NV_BLOCK_K // B_K_THREADS
        else:
            ROW_SLOTS_PER_SCALE = 1
        B_SCALE_SLOTS = B_ROWS_PER_THREAD // ROW_SLOTS_PER_SCALE
        b_packed_fragment = fx.make_rmem_tensor(B_ROWS_PER_THREAD, fx.Uint32)
        b_scale_fragment = fx.make_rmem_tensor(B_SCALE_SLOTS, fx.Uint64)

    # MMA copies for A and B.
    a_group_staging_tiled = fx.flat_divide(a_group_staging_view, (GROUP_TILE_M, MMA_K))
    a_group_staging_mma_initial_view = fx.slice(
        a_group_staging_tiled, (None, None, 0, 0)
    )
    # WMMA consumes one MMA_K step at a time.
    a_r_tile = thread_mma.make_fragment_A(a_group_staging_mma_initial_view)
    if fx.const_expr(LEFT_IN_REGISTERS):
        # Divide the three fragment axes into three inner and three outer axes.
        # For example, (16, 2, 2) becomes (16, 2, 1, 1, 1, 2) for two K steps.
        a_compute_tiled = fx.flat_divide(
            a_compute_fragment, (MMA_K, GROUP_TILE_M // (MMA_M * WAVES_M), 1)
        )
        a_r_destination = a_r_tile
    else:
        a_lds2reg_thread_copy = fx.make_tiled_copy_A(copy_16b, mma).get_slice(
            thread_id_in_wave_group
        )
        a_r_destination = a_lds2reg_thread_copy.retile(a_r_tile)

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
        B_COLUMNS_PER_THREAD = GROUP_TILE_N // (MMA_N * WAVES_N)
        B_REGISTER_SCALE_SLOTS = STAGE_K // NV_BLOCK_K
        b_register_codes = fx.make_rmem_tensor(
            (STAGE_K // 8) * B_COLUMNS_PER_THREAD, fx.Uint32
        )
        b_register_scale_bytes = fx.make_rmem_tensor(
            B_REGISTER_SCALE_SLOTS * B_COLUMNS_PER_THREAD, fx.Uint8
        )
        b_compute_tiled = fx.flat_divide(
            b_compute_fragment, (MMA_K, B_COLUMNS_PER_THREAD, 1)
        )
        # gfx11 WMMA duplicates each lane's B column in the other half-wave.
        wave_n = thread_id_in_wave_group // 32 // WAVES_M
        b_first_column = output_group_col * GROUP_TILE_N + wave_n * MMA_N
        b_first_column = b_first_column + thread_id_in_wave_group % MMA_N
    else:
        row_shape, row_strides, _ = b_lds_row_layout
        b_row_offsets = fx.make_layout(row_shape, row_strides)
        b_group_staging_tiled = fx.flat_divide(
            b_group_staging_view, (GROUP_TILE_N, MMA_K)
        )

        # One K=16 slice of B determines the operand register shape.
        b_group_staging_initial_view = fx.slice(
            b_group_staging_tiled, (None, None, 0, 0)
        )

        b_group_staging2reg_copy_plan = fx.make_tiled_copy_B(copy_16b, mma)

        b_lds2reg_thread_copy = b_group_staging2reg_copy_plan.get_slice(
            thread_id_in_wave_group
        )

        b_r_tile = thread_mma.make_fragment_B(b_group_staging_initial_view)

        b_r_destination = b_lds2reg_thread_copy.retile(b_r_tile)

    def copy_repacked_group(column, k_group, packed_bytes, scale_byte):
        if fx.const_expr(FIXED_SCALE):
            packed_source = fx.slice(
                packed_groups,
                (0, 0, 0, None, column // 64, k_group // 4, column % 64, k_group % 4),
            )
            scale_source = fx.slice(
                scale_groups,
                (0, 0, 0, None, column // 64, k_group // 4, column % 64, k_group % 4),
            )
            fx.copy(group_packed_copy, packed_source, packed_bytes)
            fx.copy(group_scale_copy, scale_source, scale_byte)
        else:
            # A WMMA lane owns one channel. Gather its nibble across a K16 group.
            fx.copy(
                byte_copy,
                fx.slice(channel_scales, (0, None, k_group, column)),
                scale_byte,
            )
            pair_byte = fx.make_rmem_tensor(1, fx.Uint8)
            shift = (column % 2) * 4
            pair_column = column // 2
            for byte_id in fx.range_constexpr(NV_BLOCK_K // 2):
                row = k_group * NV_BLOCK_K + 2 * byte_id
                fx.copy(byte_copy, fx.slice(packed_pairs, (0, None, row, pair_column)), pair_byte)
                low = (fx.Uint8(pair_byte[0]) >> shift) & 15
                fx.copy(byte_copy, fx.slice(packed_pairs, (0, None, row + 1, pair_column)), pair_byte)
                high = (fx.Uint8(pair_byte[0]) >> shift) & 15
                packed_bytes[byte_id] = (low | (high << 4)).to(fx.Uint8)

    def load_repacked_group(column, k_group):
        packed_bytes = fx.make_rmem_tensor(NV_BLOCK_K // 2, fx.Uint8)
        scale_byte = fx.make_rmem_tensor(1, fx.Uint8)
        if fx.const_expr(HAS_N_TAIL or HAS_K_TAIL):
            packed_bytes.fill(0)
            scale_byte.fill(0)
            if (column < n) & (k_group < SCALE_ROWS):
                copy_repacked_group(column, k_group, packed_bytes, scale_byte)
        else:
            copy_repacked_group(column, k_group, packed_bytes, scale_byte)
        return packed_bytes.load().bitcast(fx.Uint32), fx.Uint8(scale_byte[0])

    def load_repacked_registers(tile_k):
        for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
            column = b_first_column + column_slot * MMA_N * WAVES_N
            for scale_slot in fx.range_constexpr(B_REGISTER_SCALE_SLOTS):
                words, scale = load_repacked_group(
                    column, tile_k * B_REGISTER_SCALE_SLOTS + scale_slot
                )
                slot = column_slot * B_REGISTER_SCALE_SLOTS + scale_slot
                b_register_codes[2 * slot] = words[0]
                b_register_codes[2 * slot + 1] = words[1]
                b_register_scale_bytes[slot] = scale

    def load_tiled_stage(tile_k, repacked_words, repacked_scales):
        for slot in fx.range_constexpr(REPACKED_GROUPS_PER_THREAD):
            group_id = thread_id_in_wave_group + slot * THREADS_PER_GROUP
            local_column = group_id // REPACKED_K_GROUPS
            local_k_group = group_id % REPACKED_K_GROUPS
            column = output_group_col * GROUP_TILE_N + local_column
            k_group = tile_k * REPACKED_K_GROUPS + local_k_group
            valid = (
                True
                if REPACKED_GROUPS % THREADS_PER_GROUP == 0
                else group_id < REPACKED_GROUPS
            )
            if valid:
                words, scale = load_repacked_group(column, k_group)
                repacked_words[2 * slot] = words[0]
                repacked_words[2 * slot + 1] = words[1]
                repacked_scales[slot] = scale

    def load_nonempty_stage(tile_k):
        a_block_view = fx.slice(a_block_tiles, (None, None, block_row, tile_k))
        a_group_tiles = fx.flat_divide(a_block_view, (GROUP_TILE_M, STAGE_K))
        a_group_view = fx.slice(a_group_tiles, (None, None, group_row, 0))
        a_source = a_global_thread_copy.partition_S(a_group_view)

        if fx.const_expr(RIGHT_IN_REGISTERS):
            load_repacked_registers(tile_k)
        elif fx.const_expr(FIXED_SCALE):
            load_tiled_stage(tile_k, repacked_words, repacked_scales)
        else:
            first_row = tile_k * STAGE_K + b_k_lane
            word_col = global_col // 8
            for row_slot in fx.range_constexpr(B_ROWS_PER_THREAD):
                row = first_row + row_slot * B_K_THREADS
                chunk = fx.make_rmem_tensor(4, fx.Uint8)
                fx.copy(
                    packed_copy, fx.slice(packed_words, (0, None, row, word_col)), chunk
                )
                b_packed_fragment[row_slot] = chunk.load().bitcast(fx.Uint32)[0]
            for scale_slot in fx.range_constexpr(B_SCALE_SLOTS):
                if fx.const_expr(STAGE_K == NV_BLOCK_K):
                    # A K16 stage is exactly one scale group across all its lanes.
                    group = tile_k
                else:
                    group = (
                        first_row + scale_slot * ROW_SLOTS_PER_SCALE * B_K_THREADS
                    ) // NV_BLOCK_K
                chunk = fx.make_rmem_tensor(8, fx.Uint8)
                fx.copy(
                    scale_copy, fx.slice(scale_words, (0, None, group, word_col)), chunk
                )
                b_scale_fragment[scale_slot] = chunk.load().bitcast(fx.Uint64)[0]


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
                thread_coordinates = a_global_thread_copy.partition_S(
                    group_coordinates
                )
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
            elif fx.const_expr(FIXED_SCALE):
                repacked_words.fill(0)
                repacked_scales.fill(0)
            else:
                b_packed_fragment.fill(0)
                b_scale_fragment.fill(0)
            if stage_exists:
                load_nonempty_stage(tile_k)
        else:
            load_nonempty_stage(tile_k)

    if fx.const_expr(FIXED_SCALE):
        palette_buffer = fx.rocdl.make_buffer_tensor(b_tensor_scale, max_size=False)
        palettes = fx.flat_divide(palette_buffer, (1, 4))
        palette_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
    else:
        tensor_scale = fx.Float32(b_tensor_scale[0])
        if fx.const_expr(SCALE_IS_DIVISOR):
            tensor_scale = fx.Float32(1.0) / tensor_scale

    def load_palette_row(scale_byte):
        # Preserve the unsigned byte index for signed E4M3 scales.
        palette = fx.make_rmem_tensor(4, fx.Int32)
        fx.copy(
            palette_copy,
            fx.slice(
                palettes, (0, None, fx.Int32(scale_byte) & 255, 0)
            ),
            palette,
        )
        lo0, lo1 = fx.Uint32(palette[0]), fx.Uint32(palette[1])
        hi0, hi1 = fx.Uint32(palette[2]), fx.Uint32(palette[3])
        return lo0, lo1, hi0, hi1

    def decode_palette_word(word, lo0, lo1, hi0, hi1, valid_k):
        ev = word & 0x07070707
        od = (word >> 4) & 0x07070707
        even_lo = fx.Uint32(fx.rocdl.perm_b32(lo1, lo0, ev))
        even_hi = fx.Uint32(fx.rocdl.perm_b32(hi1, hi0, ev)) ^ (
            (word << 4) & 0x80808080
        )
        odd_lo = fx.Uint32(fx.rocdl.perm_b32(lo1, lo0, od))
        odd_hi = fx.Uint32(fx.rocdl.perm_b32(hi1, hi0, od)) ^ (
            word & 0x80808080
        )
        decoded = fx.make_rmem_tensor(8, fx.BFloat16)
        # Interleave low/high bytes into BF16 pairs, then restore K order.
        halves = fx.make_rmem_tensor(4, fx.Uint32)
        for half in fx.range_constexpr(2):
            interleave = fx.Uint32(0x05010400 + 0x02020202 * half)
            ev_pair = fx.Uint32(
                fx.rocdl.perm_b32(fx.Uint32(even_hi), even_lo, interleave)
            )
            od_pair = fx.Uint32(
                fx.rocdl.perm_b32(fx.Uint32(odd_hi), odd_lo, interleave)
            )
            for pair in fx.range_constexpr(2):
                indices = fx.Uint32(0x05040100 + 0x02020202 * pair)
                value = fx.Uint32(
                    fx.rocdl.perm_b32(od_pair, ev_pair, indices)
                )
                if fx.const_expr(HAS_K_TAIL or HAS_EMPTY_K_STAGES):
                    value = valid_k.select(value, fx.Uint32(0))
                halves[2 * half + pair] = value
        decoded.store(halves.load().bitcast(fx.BFloat16))
        return decoded

    def publish_tiled_stage(tile_k):
        for slot in fx.range_constexpr(REPACKED_GROUPS_PER_THREAD):
            group_id = thread_id_in_wave_group + slot * THREADS_PER_GROUP
            valid = (
                True
                if REPACKED_GROUPS % THREADS_PER_GROUP == 0
                else group_id < REPACKED_GROUPS
            )
            if valid:
                lo0, lo1, hi0, hi1 = load_palette_row(repacked_scales[slot])
                valid_k = True
                if fx.const_expr(HAS_K_TAIL or HAS_EMPTY_K_STAGES):
                    k_group = (
                        tile_k * REPACKED_K_GROUPS + group_id % REPACKED_K_GROUPS
                    )
                    valid_k = k_group < SCALE_ROWS
                # The scale row supplies both eight-weight words of this group.
                for word_slot in fx.range_constexpr(2):
                    word = fx.Uint32(repacked_words[2 * slot + word_slot])
                    decoded = decode_palette_word(word, lo0, lo1, hi0, hi1, valid_k)
                    destination = fx.make_view(
                        fx.get_iter(b_group_staging_view)
                        + fx.get_scalar(
                            fx.crd2idx(group_id // REPACKED_K_GROUPS, b_row_offsets)
                        )
                        + (group_id % REPACKED_K_GROUPS) * NV_BLOCK_K
                        + word_slot * 8,
                        fx.make_layout(8, 1),
                    )
                    fx.copy(copy_128b, decoded, destination)

    def publish_b_registers(tile_k):
        for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
            for scale_slot in fx.range_constexpr(B_REGISTER_SCALE_SLOTS):
                scale_byte = fx.Uint8(
                    b_register_scale_bytes[column_slot * B_REGISTER_SCALE_SLOTS + scale_slot]
                ).to(fx.Int32)
                if fx.const_expr(FIXED_SCALE):
                    lo0, lo1, hi0, hi1 = load_palette_row(scale_byte)
                else:
                    block_scale = _decode_e4m3_scale(scale_byte)
                for chunk_in_scale in fx.range_constexpr(NV_BLOCK_K // 8):
                    chunk = scale_slot * (NV_BLOCK_K // 8) + chunk_in_scale
                    word = fx.Uint32(
                        b_register_codes[column_slot * (STAGE_K // 8) + chunk]
                    )
                    if fx.const_expr(FIXED_SCALE):
                        valid_k = True
                        if fx.const_expr(HAS_K_TAIL or HAS_EMPTY_K_STAGES):
                            valid_k = tile_k * STAGE_K + chunk * 8 < k
                        decoded = decode_palette_word(word, lo0, lo1, hi0, hi1, valid_k)
                    else:
                        even_magnitudes, odd_magnitudes = _lookup_e2m1_magnitudes(word)
                    for value_id in fx.range_constexpr(8):
                        local_k = chunk * 8 + value_id
                        if fx.const_expr(FIXED_SCALE):
                            value = decoded[value_id]
                        else:
                            value = _lookup_weight(
                                word, even_magnitudes, odd_magnitudes, value_id
                            )
                            value = ((value * block_scale) * tensor_scale).to(fx.BFloat16)
                            if fx.const_expr(HAS_K_TAIL or HAS_EMPTY_K_STAGES):
                                valid_k = tile_k * STAGE_K + local_k < k
                                value = valid_k.select(value, fx.BFloat16(0.0))
                        b_compute_fragment[
                            (local_k % MMA_K, column_slot, local_k // MMA_K)
                        ] = value

    def publish_stage(tile_k):
        if fx.const_expr(LEFT_IN_REGISTERS):
            # Make the prefetched A stage current within each lane. This frees
            # the staging registers for the next global load.
            fx.copy(copy_16b, a_staging_fragment, a_compute_fragment)
        else:
            fx.copy(copy_128b, a_staging_fragment, a_staging_destination)
        if fx.const_expr(RIGHT_IN_REGISTERS):
            publish_b_registers(tile_k)
        elif fx.const_expr(FIXED_SCALE):
            publish_tiled_stage(tile_k)
        else:
            b_decoded_scales = fx.make_rmem_tensor(8, fx.Float32)
            for scale_slot in fx.range_constexpr(B_SCALE_SLOTS):
                b_scale_word = fx.Uint64(b_scale_fragment[scale_slot])
                for value_id in fx.range_constexpr(8):
                    b_scale_byte = ((b_scale_word >> (value_id * 8)) & 255).to(fx.Int32)
                    b_decoded_scales[value_id] = _decode_e4m3_scale(b_scale_byte)

                # Publish all rows that use this scale word before decoding the next.
                for row_in_scale in fx.range_constexpr(ROW_SLOTS_PER_SCALE):
                    row_slot = scale_slot * ROW_SLOTS_PER_SCALE + row_in_scale
                    local_row = b_k_lane + row_slot * B_K_THREADS
                    b_packed_word = fx.Uint32(b_packed_fragment[row_slot])
                    even_magnitudes, odd_magnitudes = _lookup_e2m1_magnitudes(
                        b_packed_word
                    )
                    b_staging_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                    for value_id in fx.range_constexpr(8):
                        value = _lookup_weight(
                            b_packed_word, even_magnitudes, odd_magnitudes, value_id
                        )
                        b_block_scale = fx.Float32(b_decoded_scales[value_id])
                        scaled = (value * b_block_scale) * tensor_scale
                        if fx.const_expr(HAS_K_TAIL or HAS_EMPTY_K_STAGES):
                            valid_k = tile_k * STAGE_K + local_row < k
                            scaled = valid_k.select(scaled, fx.Float32(0.0))
                        b_staging_fragment[value_id] = scaled.to(fx.BFloat16)
                    b_lds_destination = fx.make_view(
                        fx.get_iter(b_group_staging_view)
                        + fx.get_scalar(fx.crd2idx(local_row, b_row_offsets))
                        + b_col,
                        fx.make_layout(8, 1),
                    )
                    fx.copy(copy_128b, b_staging_fragment, b_lds_destination)
        lds_barrier()

    def compute_stage():
        for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
            if fx.const_expr(LEFT_IN_REGISTERS):
                # Keep the three inner axes that match a_r_tile. The outer
                # register-slot and M axes have one tile each, so only K varies.
                # The copy below moves this chunk into a_r_tile within the lane.
                a_source = fx.slice(a_compute_tiled, (None, None, None, 0, 0, inner_k))
            else:
                a_mma_view = fx.slice(a_group_staging_tiled, (None, None, 0, inner_k))
                a_source = a_lds2reg_thread_copy.partition_S(a_mma_view)
            if fx.const_expr(RIGHT_IN_REGISTERS):
                b_source = fx.slice(b_compute_tiled, (None, None, None, 0, 0, inner_k))
            else:
                b_mma_view = fx.slice(
                    b_group_staging_tiled, (None, None, 0, inner_k)
                )
                b_source = b_lds2reg_thread_copy.partition_S(b_mma_view)
            fx.copy(copy_16b, a_source, a_r_destination)
            fx.copy(copy_16b, b_source, b_r_destination)
            fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)

    # Prime one stage, then prefetch the next stage before consuming the current one.
    # Equal ceiling-counted slots cover K once. Surplus stages load zeros.
    tiles_per_split = fx.ceildiv(k, STAGE_K * SPLIT_K).value
    initial_tile_k = split_id * tiles_per_split
    load_stage(initial_tile_k)
    publish_stage(initial_tile_k)

    full_groups, tail_stages = divmod(tiles_per_split - 1, K_UNROLL)
    for group_k in range(full_groups):
        for step in fx.range_constexpr(K_UNROLL):
            next_tile_k = initial_tile_k + group_k * K_UNROLL + step + 1
            load_stage(next_tile_k)
            compute_stage()
            lds_barrier()
            publish_stage(next_tile_k)
    for tail in fx.range_constexpr(tail_stages):
        next_tile_k = initial_tile_k + full_groups * K_UNROLL + tail + 1
        load_stage(next_tile_k)
        compute_stage()
        lds_barrier()
        publish_stage(next_tile_k)

    # Drain the last published stage.
    compute_stage()
    lds_barrier()

    def store_output():
        c_registers = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
        for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
            c_registers[slot] = c_accum[slot].to(fx.BFloat16)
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

    if SPLIT_K == 1:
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
            # Same-stream launches can reuse the workspace without a clear kernel.
            fx.generic_store(
                counter_ptr,
                fx.Int32(0),
                memory_order=fx.AtomicOrdering.Release,
                syncscope=fx.rocdl.SyncScope.Agent,
            )
            scf.yield_([])


@flyc.jit
def _launch_matmul_nvfp4_repacked(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    b_tensor_scale: fx.Tensor,
    c: fx.Tensor,
    partials,
    counters,
    m: fx.Constexpr,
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
    B_LDS_MODE: fx.Constexpr,
    SCALE_IS_DIVISOR: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
):
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    THREADS_PER_BLOCK = THREADS_PER_GROUP * WAVE_GROUPS
    _matmul_nvfp4_repacked(
        a,
        b_packed,
        b_scales,
        b_tensor_scale,
        c,
        partials,
        counters,
        m,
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
        B_LDS_MODE=B_LDS_MODE,
        SCALE_IS_DIVISOR=SCALE_IS_DIVISOR,
        GROUP_M=GROUP_M,
        SPLIT_K=SPLIT_K,
    ).launch(
        grid=(
            fx.ceildiv(m, BLOCK_M) * fx.ceildiv(n, BLOCK_N) * SPLIT_K,
            1,
            1,
        ),
        block=(THREADS_PER_BLOCK, 1, 1),
        stream=stream,
    )


@lru_cache(maxsize=128)
def _workspace_for(config, shape, device, stream, capture_id):
    """Cache buffers per config/device/stream/capture; this never launches GEMM."""
    if config.split_k == 1:
        return None
    m, n, _ = shape
    physical_m = config.group_tile_m * config.wave_groups_m
    tiles = (
        (math.ceil(m / physical_m))
        * config.wave_groups_m
        * (math.ceil(n / (config.group_tile_n * config.wave_groups_n)))
        * config.wave_groups_n
    )
    partial_count = tiles * config.split_k * config.group_tile_m * config.group_tile_n
    counter_count = tiles * config.compute_threads
    with torch.cuda.device(device), torch.cuda.stream(stream):
        partials = torch.empty(partial_count + 16, dtype=torch.float32, device=device)
        counters = torch.zeros(counter_count + 16, dtype=torch.int32, device=device)
        partials[-16:] = -777
        counters[-16:] = -123
    return partials, counters


def check_workspace(workspace):
    if workspace is None:
        return
    partials, counters = workspace
    assert torch.all(partials[-16:] == -777).item(), "Partial sentinel changed"
    assert torch.all(counters[-16:] == -123).item(), "Counter sentinel changed"
    assert torch.all(counters[:-16] == 0).item(), "Arrival counters not reset"


@lru_cache(None)
def _capture_info_function():
    runtime = ctypes.CDLL("libamdhip64.so")
    function = runtime.hipStreamGetCaptureInfo
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_ulonglong),
    ]
    function.restype = ctypes.c_int
    return function


def _capture_id(stream):
    if not torch.cuda.is_current_stream_capturing():
        return 0
    status, identifier = ctypes.c_int(), ctypes.c_ulonglong()
    error = _capture_info_function()(
        ctypes.c_void_p(stream.cuda_stream),
        ctypes.byref(status),
        ctypes.byref(identifier),
    )
    if error:
        raise RuntimeError(f"hipStreamGetCaptureInfo failed: {error}")
    return identifier.value + 1  # Reserve zero for ordinary eager calls.


def matmul_nvfp4_repacked(
    a,
    prepared,
    b_tensor_scale=None,
    *,
    out=None,
    config=None,
    stream=None,
    scale_is_divisor=False,
):
    """Fuse prepared NVFP4 decode and WMMA using the layout chosen at load time."""
    if not isinstance(prepared, RepackedWeights):
        raise TypeError("expected the result of repack_nvfp4_weights")
    b_packed, b_scales, n = prepared.packed, prepared.scales, prepared.channels
    if type(n) is not int or n <= 0:
        raise ValueError("prepared weights must have a positive channel count")
    c = out
    for name, tensor in (
        ("activations", a),
        ("packed_weights", b_packed),
        ("scales", b_scales),
    ):
        if type(tensor) not in (torch.Tensor, torch.nn.Parameter):
            raise TypeError(f"{name} must be a torch.Tensor")
    if a.dtype != torch.bfloat16 or not a.is_cuda:
        raise TypeError("activations must be a BF16 ROCm GPU tensor")
    if b_packed.dtype != torch.uint8 or b_scales.dtype not in (
        torch.uint8,
        torch.float8_e4m3fn,
    ):
        raise TypeError(
            "packed_weights must use uint8 and scales must use E4M3FN bytes"
        )
    if any(t.device != a.device for t in (b_packed, b_scales)):
        raise ValueError("all tensors must be on the same device")
    for name, tensor in (
        ("activations", a),
        ("packed_weights", b_packed),
        ("scales", b_scales),
    ):
        if (
            not tensor.is_cuda
            or tensor.layout != torch.strided
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} must be contiguous on a ROCm GPU")
        if tensor.is_neg():
            raise ValueError(f"{name} must not be a negative view")
        if torch.is_grad_enabled() and tensor.requires_grad:
            raise RuntimeError("matmul_nvfp4_repacked does not support autograd")
    if a.ndim != 2:
        raise ValueError("activations must be a 2-D row-major matrix")
    m, k = a.shape
    fixed_scale = prepared.palette is not None
    if fixed_scale:
        if b_tensor_scale is not None or scale_is_divisor:
            raise ValueError("the tensor scale is already bound to these weights")
        tiles = (math.ceil(n / 64), math.ceil(k / 64), 64)
        if (
            k != prepared.k
            or k % NV_BLOCK_K
            or b_packed.shape != (*tiles, 32)
            or b_scales.shape != (*tiles, 4)
        ):
            raise ValueError("invalid K64 by 64-channel weight or scale blocks")
        b_tensor_scale = prepared.palette
        if (
            b_tensor_scale.shape != (256, 4)
            or b_tensor_scale.dtype != torch.int32
            or not b_tensor_scale.is_contiguous()
            or b_tensor_scale.device != a.device
            or b_tensor_scale.data_ptr() % 16
        ):
            raise ValueError("expected an aligned 256 by 4 int32 scale palette")
    else:
        padded_n = 8 * math.ceil(n / 8)
        if (
            k % NV_BLOCK_K
            or b_packed.shape != (k, padded_n // 2)
            or b_scales.shape != (k // NV_BLOCK_K, padded_n)
        ):
            raise ValueError(
                "expected prepared NVFP4 matrices with eight-channel alignment"
            )
        if not isinstance(b_tensor_scale, torch.Tensor) or (
            b_tensor_scale.dtype != torch.float32
            or b_tensor_scale.shape not in ((), (1,))
            or b_tensor_scale.device != b_packed.device
            or b_tensor_scale.layout != torch.strided
            or b_tensor_scale.is_neg()
        ):
            raise ValueError(
                "b_tensor_scale must be an FP32 scalar or length-one tensor on the input GPU"
            )
        if torch.is_grad_enabled() and b_tensor_scale.requires_grad:
            raise RuntimeError("NVFP4 dequantization does not support autograd")

    shape = (m, n, k)
    if c is not None:
        if type(c) not in (torch.Tensor, torch.nn.Parameter):
            raise TypeError("out must be a torch.Tensor")
        if c.dtype != torch.bfloat16 or c.shape != (m, n):
            raise ValueError("out must be a BF16 matrix with shape (M,N)")
        if (
            c.device != a.device
            or c.layout != torch.strided
            or not c.is_contiguous()
            or c.is_neg()
        ):
            raise ValueError("out must be contiguous on the input device")
        if torch.is_grad_enabled() and c.requires_grad:
            raise RuntimeError("matmul_nvfp4_repacked does not support autograd")
        output_start = c.data_ptr()
        output_stop = output_start + c.numel() * c.element_size()
        for name, tensor in (
            ("activations", a),
            ("packed_weights", b_packed),
            ("scales", b_scales),
            ("b_tensor_scale", b_tensor_scale),
        ):
            input_start = tensor.data_ptr()
            input_stop = input_start + tensor.numel() * tensor.element_size()
            if output_start < input_stop and input_start < output_stop:
                raise ValueError(f"out must not overlap {name}")
    if stream is not None and stream.device != a.device:
        raise ValueError("stream and inputs must use the same device")
    if torch.version.hip is None:
        raise RuntimeError("This lesson requires ROCm")
    arch = torch.cuda.get_device_properties(a.device).gcnArchName.split(":")[0]
    if arch not in ("gfx1151", "gfx1152"):
        raise RuntimeError(
            f"This software-dequantized lesson requires gfx1151/gfx1152; detected {arch}"
        )

    if config is None:
        config = default_config(shape, arch=arch, fixed_scale=fixed_scale)
    elif fixed_scale:
        config = TiledConfig(**vars(config))
    elif isinstance(config, TiledConfig):
        config = Config(**vars(config))
    validate_config(config, shape)

    if b_packed.data_ptr() % (8 if fixed_scale else 4) or (
        not fixed_scale and b_scales.data_ptr() % 8
    ):
        raise ValueError("prepared weight and scale word loads require aligned storage")

    supplied_out = c is not None
    with torch.cuda.device(a.device), torch.cuda.stream(stream):
        current_stream = torch.cuda.current_stream(a.device)
        if c is None:
            c = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        partials, counters = fx.Empty(), fx.Empty()
        if config.split_k > 1:
            workspace = _workspace_for(
                config,
                shape,
                a.device,
                current_stream,
                _capture_id(current_stream),
            )
            partials, counters = (storage[:-16] for storage in workspace)
        _launch_matmul_nvfp4_repacked(
            a,
            b_packed,
            b_scales.view(torch.uint8),
            b_tensor_scale if fixed_scale else b_tensor_scale.reshape(1),
            c,
            partials,
            counters,
            m,
            n,
            k,
            stream=fx.Stream(current_stream),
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
            B_LDS_MODE="baseline" if config.right_in_registers else config.b_lds_mode,
            SCALE_IS_DIVISOR=scale_is_divisor,
            GROUP_M=config.traversal_group_m,
            SPLIT_K=config.split_k,
        )
        if supplied_out:
            torch.autograd.graph.increment_version(c)
    return c


def _reference_b(b_packed, b_scales, b_tensor_scale, k):
    block_scales = b_scales.view(torch.float8_e4m3fn).float().T
    codes = torch.stack((b_packed & 15, b_packed >> 4), dim=-1)
    codes = codes.reshape(b_packed.shape[0], k).T
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    magnitude = levels[(codes & 7).long()]
    values = torch.where((codes & 8) != 0, -magnitude, magnitude)
    row_scales = block_scales.repeat_interleave(NV_BLOCK_K, dim=0)
    return (values * row_scales * b_tensor_scale).bfloat16()


def _trace_inputs():
    m, _, k = TRACE_SHAPE
    a = torch.zeros((m, k), dtype=torch.bfloat16)
    a[0, 16] = 1
    a[1, 15:17] = 1
    packed = torch.tensor([[0x22] * (k // 2), [0x44] * (k // 2)], dtype=torch.uint8)
    scales = torch.tensor([[0x38, 0x3C], [0x38, 0x38]], dtype=torch.uint8)
    return a, packed, scales, torch.tensor(2.0, dtype=torch.float32)


def _check_matmul(inputs, config, *, scale_is_divisor=False, fixed_scale=False):
    a_cpu, b_packed_cpu, b_scales_cpu, b_tensor_scale_cpu = inputs
    m, k = a_cpu.shape
    multiplier = (
        b_tensor_scale_cpu.reciprocal() if scale_is_divisor else b_tensor_scale_cpu
    )
    expected_b = _reference_b(b_packed_cpu, b_scales_cpu, multiplier, k)
    n = expected_b.shape[1]
    expected = (a_cpu.float() @ expected_b.float()).bfloat16()
    a, b_packed, b_scales, b_tensor_scale = (tensor.cuda() for tensor in inputs)
    storage = torch.full((m * n + 16,), -99, dtype=torch.bfloat16, device=a.device)
    c = storage[:-16].view(m, n)
    if fixed_scale:
        config = TiledConfig(**vars(config))
        prepared = repack_nvfp4_weights(
            b_packed, b_scales, b_tensor_scale, scale_is_divisor=scale_is_divisor
        )
    else:
        prepared = repack_nvfp4_weights(b_packed, b_scales)
    for _ in range(2):
        c.fill_(float("nan"))
        assert (
            matmul_nvfp4_repacked(
                a,
                prepared,
                None if fixed_scale else b_tensor_scale,
                out=c,
                config=config,
                scale_is_divisor=scale_is_divisor and not fixed_scale,
            )
            is c
        )
    torch.testing.assert_close(
        c.cpu(), expected, rtol=0.016, atol=0.03125, equal_nan=True
    )
    assert (storage[-16:] == -99).all().item()
    if config.split_k > 1:
        stream = torch.cuda.current_stream(a.device)
        check_workspace(
            _workspace_for(config, (m, n, k), a.device, stream, _capture_id(stream))
        )
    return c


def _random_inputs(shape, seed=13):
    m, n, k = shape
    if k % NV_BLOCK_K:
        raise ValueError("K must be divisible by 16")
    rng = torch.Generator().manual_seed(seed)
    a = torch.randn(m, k, generator=rng).bfloat16()
    packed_shape, scale_shape = (n, k // 2), (n, k // NV_BLOCK_K)
    b_packed = torch.randint(256, packed_shape, generator=rng, dtype=torch.uint8)
    scale_codes = torch.tensor(
        [0, 1, 0x18, 0x31, 0x38, 0x3C, 0x42, 0x48], dtype=torch.uint8
    )
    b_scales = scale_codes[torch.randint(len(scale_codes), scale_shape, generator=rng)]
    b_tensor_scale = torch.tensor([0.625], dtype=torch.float32)
    return a, b_packed, b_scales, b_tensor_scale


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


def _check_scale_codes():
    # An identity activation exposes all 16 signed codes for every E4M3FN byte.
    a = torch.eye(16, dtype=torch.bfloat16, device="cuda")
    codes = torch.arange(16, dtype=torch.uint8, device="cuda")
    packed = (codes[::2] | (codes[1::2] << 4)).repeat(256, 1)
    scales = torch.arange(256, device="cuda").byte().reshape(256, 1)
    divisor = torch.tensor(-1.75, device="cuda")
    reference = _reference_b(packed.cpu(), scales.cpu(), divisor.cpu().reciprocal(), 16)
    prepared = repack_nvfp4_weights(packed, scales, divisor, scale_is_divisor=True)
    divisor.fill_(1)  # The prepared table owns the load-time scale.
    actual = matmul_nvfp4_repacked(a, prepared)
    torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0, equal_nan=True)


def solve():
    _check_repack()
    assert _staging_threads(64, 32) == (4, 8)
    _check_scale_codes()
    inputs = _trace_inputs()
    config = Config(stage_k=32, waves_per_group_n=1, split_k=1, k_unroll=1)
    for fixed_scale in (False, True):
        for mode in ("baseline", "padding", "padding_swizzle"):
            cfg = replace(config, b_lds_mode=mode)
            c = _check_matmul(
                inputs, cfg, scale_is_divisor=True, fixed_scale=fixed_scale
            )
            assert c.tolist() == [[0.75, 1.0], [1.25, 2.0]]
            _check_matmul(
                _random_inputs((33, 67, 80)),
                replace(cfg, split_k=2, left_in_registers=False),
                fixed_scale=fixed_scale,
            )
        for stage_k in (16, 64):
            _check_matmul(
                _random_inputs((17, 21, 80)),
                replace(
                    config, stage_k=stage_k, split_k=2, b_lds_mode="padding_swizzle"
                ),
                fixed_scale=fixed_scale,
            )
        for left_in_registers in (False, True):
            _check_matmul(
                _random_inputs((17, 21, 80)),
                replace(
                    config, split_k=4, left_in_registers=left_in_registers,
                    right_in_registers=True,
                ),
                fixed_scale=fixed_scale,
            )
    _check_matmul(
        _random_inputs((32, 128, 1024)),
        Config(
            group_tile_m=32,
            group_tile_n=64,
            stage_k=16,
            waves_per_group_m=2,
            waves_per_group_n=1,
            split_k=4,
            k_unroll=2,
        ),
    )
    return "C = [[0.75, 1.0], [1.25, 2.0]] for all three B staging modes."


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
