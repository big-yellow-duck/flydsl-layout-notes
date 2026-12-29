"""One persistent FP8 weight layout, logical BF16 inputs and outputs, gfx11."""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, scf
from flydsl.expr.typing import Vector

WAVE_SIZE = 32
MMA_K = 16


@dataclass(frozen=True, kw_only=True)
class Config:
    """One complete launch. Only A and C have a dynamic row count."""

    name: str
    block_m: int
    block_n: int
    stage_k: int
    waves_m: int
    waves_n: int
    split_k: int
    group_m: int
    lds_buffer_stages: int
    lds_mode: str
    overlap: bool
    stagger_k: int
    dot: bool
    decode_order: str = "even"
    wave_groups_n: int = 1
    operand_path: str = "shared"
    left_cache_modifier: int = 0
    right_cache_modifier: int = 0
    k_unroll: int = 1
    prefetch: str = "none"
    grid_split: bool = False
    tail_width: int = 1
    accumulation_k: int = 0
    # At this column, switch to smaller tiles in the same launch. Zero
    # keeps the regular grid. Both shapes use the same wave arrangement.
    edge_start: int = 0
    edge_m: int = 0
    edge_n: int = 0

    def __post_init__(self):
        if (self.edge_start or self.edge_m or self.edge_n) and (
            min(self.edge_start, self.edge_m, self.edge_n) <= 0
            or self.edge_start % self.block_n
            or self.edge_start % self.edge_n
            or self.block_m % self.edge_m
            or self.edge_m % (16 * self.waves_m)
            or self.edge_n % (16 * self.waves_n)
            or self.edge_n > self.block_n
            or self.operand_path not in ("shared", "a_registers")
            or self.lds_mode != "swizzle"
            or self.stage_k != 64
            or self.dot
            or self.stagger_k
            or self.split_k != 1
            or self.wave_groups_n != 1
            or self.group_m != 1
        ):
            raise ValueError("invalid subdivision of the final column tiles")
        if self.accumulation_k and (
            self.dot
            or self.accumulation_k < 2 * self.stage_k
            or self.accumulation_k % (self.stage_k * self.k_unroll)
        ):
            raise ValueError("partial sums require at least two complete WMMA stages")
        modifiers = self.left_cache_modifier, self.right_cache_modifier
        if any(modifier not in range(8) for modifier in modifiers):
            raise ValueError("gfx11 cache modifiers must fit three bits")
        if self.k_unroll not in (1, 2, 4, 8) or self.tail_width not in (1, 2, 4):
            raise ValueError("invalid unroll or BF16 tail width")
        if self.prefetch not in ("none", "b", "both"):
            raise ValueError("unknown prefetch mode")
        if (
            self.prefetch != "none"
            and self.operand_path != "registers"
            and (
                self.dot
                or self.operand_path not in ("shared", "a_registers")
                or self.decode_order == "k8"
            )
        ):
            raise ValueError("lookahead requires direct WMMA or shared K16 loads")
        if self.split_k > 1 and self.stagger_k:
            raise ValueError("K stagger requires an unsplit reduction")
        if self.grid_split and (
            self.dot or self.split_k not in (2, 4, 8) or self.stagger_k
        ):
            raise ValueError(
                "grid split needs multiple WMMA partitions without stagger"
            )
        if self.wave_groups_n not in (1, 2, 4) or (
            self.dot and self.wave_groups_n != 1
        ):
            raise ValueError("N groups require WMMA and a group count of 1, 2 or 4")
        if self.operand_path not in (
            "shared",
            "private",
            "registers",
            "a_registers",
            "a_step",
            "b_registers",
        ):
            raise ValueError("unknown operand path")
        if self.operand_path == "b_registers" and self.decode_order != "even":
            raise ValueError("register decoding uses complete K16 fragments")
        if self.dot and self.operand_path != "shared":
            raise ValueError("operand paths apply only to WMMA")
        if not self.dot and self.block_n % (16 * self.waves_n * self.wave_groups_n):
            raise ValueError("each N group must contain complete WMMA tiles")
        if self.decode_order not in ("even", "late", "post", "word", "k8", "mid"):
            raise ValueError("unknown WMMA conversion schedule")
        if self.dot:
            if self.lds_mode != "none" or self.lds_buffer_stages != 0:
                raise ValueError("Dot waves keep both operands in registers")
        elif self.operand_path == "registers":
            if (
                self.lds_buffer_stages
                or self.lds_mode != "none"
                or self.overlap
                or self.stagger_k
                or self.stage_k % MMA_K
                or self.threads_per_split != WAVE_SIZE
            ):
                raise ValueError(
                    "direct WMMA requires one wave per group and split, no LDS staging or stagger"
                )
        elif self.lds_buffer_stages < 1:
            raise ValueError("WMMA requires at least one LDS stage")
        elif self.lds_mode not in ("baseline", "padding", "swizzle"):
            raise ValueError("WMMA requires baseline, padding or swizzle")
        elif self.lds_mode == "swizzle" and self.stage_k not in (32, 64, 128):
            raise ValueError("Swizzling requires a K32, K64 or K128 panel")

        if self.threads_per_block > 1024 or self.lds_bytes > 64 * 1024:
            raise ValueError("N groups exceed the gfx11 workgroup or LDS capacity")

    @property
    def lds_bytes(self):
        pitch = self.stage_k + (8 if self.lds_mode == "padding" else 0)
        a_copies = self.wave_groups_n if self.operand_path == "private" else 1
        rows = (
            0
            if self.operand_path in ("a_registers", "a_step")
            else a_copies * self.block_m
        )
        if self.operand_path != "b_registers":
            rows += self.block_n
        stages = 2 * pitch * rows * self.lds_buffer_stages
        if self.grid_split:
            return stages
        partials = 4 * self.block_m * self.block_n if self.split_k > 1 else 0
        return self.split_k * (stages + partials)

    @property
    def threads_per_split(self):
        """Threads in one N group that share the same K partition."""
        return WAVE_SIZE * self.waves_m * self.waves_n

    @property
    def threads_per_block(self):
        return (
            self.threads_per_split
            * (1 if self.grid_split else self.split_k)
            * self.wave_groups_n
        )


# Every preset lists all launch parameters. LDS_MODE applies to both operands.
# fmt: off
# One wave per column. No LDS allocation.
_DOT4 = Config(
    name="dot4", block_m=4, block_n=4, stage_k=512,
    waves_m=1, waves_n=4, split_k=1, group_m=1,
    lds_buffer_stages=0, lds_mode="none",
    overlap=False, stagger_k=0, dot=True,
)
_DOT8 = Config(
    name="dot8", block_m=8, block_n=4, stage_k=512,
    waves_m=1, waves_n=4, split_k=1, group_m=1,
    lds_buffer_stages=0, lds_mode="none",
    overlap=False, stagger_k=0, dot=True,
)

# Alignment fallbacks for smaller panels.
_EDGE = Config(
    name="edge", block_m=16, block_n=16, stage_k=16,
    waves_m=1, waves_n=1, split_k=1, group_m=1,
    lds_buffer_stages=1, lds_mode="padding",
    overlap=False, stagger_k=0, dot=False,
)
_COMPACT = Config(
    name="compact", block_m=16, block_n=16, stage_k=32,
    waves_m=1, waves_n=1, split_k=1, group_m=1,
    lds_buffer_stages=2, lds_mode="padding",
    overlap=False, stagger_k=0, dot=False,
)
_THIN = Config(
    name="thin", block_m=16, block_n=16, stage_k=128,
    waves_m=1, waves_n=1, split_k=1, group_m=1,
    lds_buffer_stages=2, lds_mode="padding",
    overlap=False, stagger_k=0, dot=False,
)
_SHORT = Config(
    name="short", block_m=32, block_n=16, stage_k=64,
    waves_m=1, waves_n=1, split_k=1, group_m=1,
    lds_buffer_stages=2, lds_mode="padding",
    overlap=False, stagger_k=0, dot=False,
)

# Four waves reduce disjoint K panels within the block.
_SPLIT16 = Config(
    name="split16", block_m=16, block_n=16, stage_k=128,
    waves_m=1, waves_n=1, split_k=4, group_m=1,
    lds_buffer_stages=1, lds_mode="swizzle",
    overlap=False, stagger_k=0, dot=False,
)
_SPLIT32 = Config(
    name="split32", block_m=32, block_n=16, stage_k=128,
    waves_m=1, waves_n=1, split_k=4, group_m=1,
    lds_buffer_stages=1, lds_mode="swizzle",
    overlap=False, stagger_k=0, dot=False,
)
_SPLIT64 = Config(
    name="split64", block_m=64, block_n=16, stage_k=64,
    waves_m=1, waves_n=1, split_k=4, group_m=1,
    lds_buffer_stages=1, lds_mode="swizzle",
    overlap=False, stagger_k=0, dot=False,
)

# Cooperative WMMA blocks share decoded weights across rows.
_PAIR = Config(
    name="pair", block_m=32, block_n=16, stage_k=128,
    waves_m=2, waves_n=1, split_k=1, group_m=1,
    lds_buffer_stages=1, lds_mode="padding",
    overlap=True, stagger_k=0, dot=False,
)
_SQUARE = Config(
    name="square", block_m=64, block_n=64, stage_k=128,
    waves_m=2, waves_n=2, split_k=1, group_m=1,
    lds_buffer_stages=1, lds_mode="swizzle",
    overlap=True, stagger_k=0, dot=False,
)
_BATCH = Config(
    name="batch", block_m=64, block_n=128, stage_k=128,
    waves_m=2, waves_n=2, split_k=1, group_m=1,
    lds_buffer_stages=1, lds_mode="swizzle",
    overlap=True, stagger_k=128, dot=False,
)
_NARROW = Config(
    name="narrow", block_m=128, block_n=64, stage_k=64,
    waves_m=4, waves_n=1, split_k=1, group_m=1,
    lds_buffer_stages=2, lds_mode="padding",
    overlap=True, stagger_k=0, dot=False,
)
_WIDE = Config(
    name="wide", block_m=128, block_n=128, stage_k=128,
    waves_m=4, waves_n=2, split_k=1, group_m=1,
    lds_buffer_stages=1, lds_mode="swizzle",
    overlap=True, stagger_k=128, dot=False,
)

# Adjacent row tiles reuse B in complete groups of one, two or four.
_TALL1 = Config(
    name="tall", block_m=256, block_n=128, stage_k=64,
    waves_m=4, waves_n=2, split_k=1, group_m=1,
    lds_buffer_stages=1, lds_mode="padding",
    overlap=True, stagger_k=128, dot=False,
)
_TALL2 = Config(
    name="tall", block_m=256, block_n=128, stage_k=64,
    waves_m=4, waves_n=2, split_k=1, group_m=2,
    lds_buffer_stages=1, lds_mode="padding",
    overlap=True, stagger_k=128, dot=False,
)
_TALL4 = Config(
    name="tall", block_m=256, block_n=128, stage_k=64,
    waves_m=4, waves_n=2, split_k=1, group_m=4,
    lds_buffer_stages=1, lds_mode="padding",
    overlap=True, stagger_k=128, dot=False,
)
# fmt: on
_TALL_BY_GROUP = {1: _TALL1, 2: _TALL2, 4: _TALL4}


def _select_tile(m, n, k) -> Config:
    """Choose a tile dividing the physical weight extent."""
    if k % 32:
        return _EDGE
    if k % 64:
        return _COMPACT
    if m <= 8 and k % 1024 == 0:
        return _DOT4 if m <= 4 else _DOT8
    if m <= 16 and k % 128 == 0:
        return _SPLIT16 if k % 512 == 0 else _THIN
    if n <= 5120 and k % 512 == 0 and m <= 64:
        return _SPLIT32 if m <= 32 else _SPLIT64
    if k % 128:
        return _SHORT
    if m <= 32:
        return _PAIR
    if n % 64:
        return _SHORT
    if m <= 64:
        return _SQUARE if n % 128 else _BATCH
    if n % 128:
        return _NARROW
    # Avoid padding a whole extra 128-row panel.
    if math.ceil(m / _WIDE.block_m) % 2:
        return _WIDE
    rows = math.ceil(m / _TALL1.block_m)
    group = 4 if rows % 4 == 0 else 2 if rows % 2 == 0 else 1
    return _TALL_BY_GROUP[group]


def _perm(hi, lo, indices):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(indices))
    )


def _to_pair(bits):
    a = (bits & 65535).to(fx.Uint16).bitcast(fx.Float16).to(fx.Float32) * 256.0
    b = (bits >> 16).to(fx.Uint16).bitcast(fx.Float16).to(fx.Float32) * 256.0
    return _perm(b.bitcast(fx.Uint32), a.bitcast(fx.Uint32), 0x07060302)


def _expand(word, rotated):
    top = fx.Uint32(0x80808080)
    if rotated:
        # The low magnitude bit is already in bit 6 of each packed byte.
        hi = word & fx.Uint32(0xBFBFBFBF)
        lo = (word << 1) & top
    else:
        hi = (word & top) | ((word >> 1) & 0x3F3F3F3F)
        lo = (word << 7) & top
    return _to_pair(_perm(hi, lo, 0x05010400)), _to_pair(_perm(hi, lo, 0x07030602))


def _dot2(x, y, acc):
    pair = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair, fx.Uint32(x).ir_value())
    right = llvm.bitcast(pair, fx.Uint32(y).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


def _load_scales(scales, block_col, block_n, owner, owners):
    """One multiplier per output column, or one shared by the whole tensor."""
    scale_global = fx.rocdl.make_buffer_tensor(scales, max_size=False)
    scale_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    if fx.size(scales.shape).to_py_value() == 1:
        source = scale_global
    else:
        n = fx.size(scales.shape).to_py_value()
        scale_row = fx.make_view(
            fx.get_iter(scale_global), fx.make_layout((1, n), (n, 1))
        )
        scale_tiles = fx.flat_divide(scale_row, (1, block_n))
        scale_block = fx.slice(scale_tiles, (None, None, 0, block_col))
        scale_thread_layout = fx.make_ordered_layout((1, owners), (1, 0))
        scale_value_layout = fx.make_ordered_layout((1, 1), (1, 0))
        scale_copy_tile, scale_copy_tv = fx.make_layout_tv(
            scale_thread_layout, scale_value_layout
        )
        scale_copy_plan = fx.make_tiled_copy(scale_atom, scale_copy_tv, scale_copy_tile)
        scale_thread_copy = scale_copy_plan.get_slice(owner)
        source = scale_thread_copy.partition_S(scale_block)
    fragment = fx.make_fragment_like(source)
    fx.copy(scale_atom, source, fragment)
    return fragment


def _panels(view, n, k, bn, bk, pn, pk):
    # Physical order [n//pn,k//pk,pn,pk]. Group each logical tile axis
    # or its outer grid axis wherever a panel boundary splits its stride.
    if bn >= pn:
        rows, row_steps = (pn, bn // pn), (pk, pn * k)
        groups, group_steps = n // bn, bn * k
    else:
        rows, row_steps = bn, pk
        groups, group_steps = (pn // bn, n // pn), (bn * pk, pn * k)
    if bk >= pk:
        cols, col_steps = (pk, bk // pk), (1, pn * pk)
        chunks, chunk_steps = k // bk, pn * bk
    else:
        cols, col_steps = bk, 1
        chunks, chunk_steps = (pk // bk, k // pk), (bk, pn * pk)
    layout = fx.make_layout(
        (rows, cols, groups, chunks), (row_steps, col_steps, group_steps, chunk_steps)
    )
    return fx.make_view(fx.get_iter(view), layout)


def _copy_valid_columns(atom, source, destination, coordinates, extent, width, first=0):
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
                valid = column + width <= extent
                if first:
                    valid = (column >= first) & valid
                predicate[(x, y, z)] = valid
    fx.copy(atom, source, destination, pred=predicate)


def _hierarchy_axis(block, inner, outer, groups, local_step, inner_step, outer_step):
    # Split each logical coordinate at the thread block boundary.
    if block < inner:
        return (
            block,
            local_step,
            (inner // block, outer // inner, groups),
            (block * local_step, inner_step, outer_step),
        )
    return (
        (inner, block // inner),
        (local_step, inner_step),
        (outer // block, groups),
        (block // inner * inner_step, outer_step),
    )


def _weight_tiles(view, bn, bk):
    if view.shape.rank == 6:
        ng, kg, nr, kr, r, w = [fx.size(view.shape[i]).to_py_value() for i in range(6)]
        pn, pk = nr * r, kr * w
        rows, rs, columns, cs = _hierarchy_axis(bn, r, pn, ng, w, r * pk, pn * kg * pk)
        cols, ks, chunks, ts = _hierarchy_axis(bk, w, pk, kg, 1, r * w, pn * pk)
        layout = fx.make_layout((rows, cols, columns, chunks), (rs, ks, cs, ts))
        return fx.make_view(fx.get_iter(view), layout)
    ng, kg, pn, pk = [fx.size(view.shape[i]).to_py_value() for i in range(4)]
    if pn == 1:
        # The entire K row is contiguous.
        rows = fx.make_view(fx.get_iter(view), fx.make_layout((ng, pk), (pk, 1)))
        return fx.flat_divide(rows, (bn, bk))
    return _panels(view, ng * pn, kg * pk, bn, bk, pn, pk)


def _load_activations(
    atom,
    reader,
    tile,
    dest,
    tv,
    copy_tile,
    tid,
    panel,
    logical_k,
    padded_k,
    bm,
    bk,
    tail_width,
    cache_modifier,
):
    source = reader.partition_S(tile)
    if logical_k == padded_k:
        fx.copy(atom, source, dest)
        return
    # Only the last partially covered stage and any wholly padded stages
    # require per-column guards. Hardware buffer bounds still handle M.
    tail = scf.IfOp((fx.Int32(panel) >= logical_k // bk).ir_value(), [], has_else=True)
    with ir.InsertionPoint(tail.then_block):
        coords = fx.make_view(
            fx.make_int_tuple((0, panel * bk)), fx.make_identity_layout((bm, bk))
        )
        dest.fill(0)
        if logical_k % bk >= 8:
            _copy_valid_columns(
                atom, source, dest, reader.partition_S(coords), logical_k, 8
            )
        if logical_k % 8:
            # Keep the K8 owner for the remaining 4, 2 and 1 element pieces.
            first = (logical_k // 8) * 8
            for width in (4, 2, 1):
                if width <= tail_width:
                    end = logical_k // width * width
                    if end > first:
                        atom_edge = fx.make_copy_atom(
                            fx.rocdl.BufferCopy(16 * width, cache_modifier), fx.BFloat16
                        )
                        narrow = fx.make_tiled_copy(atom_edge, tv, copy_tile).get_slice(
                            tid
                        )
                        _copy_valid_columns(
                            atom_edge,
                            narrow.partition_S(tile),
                            narrow.retile(dest),
                            narrow.partition_S(coords),
                            end,
                            width,
                            first,
                        )
                        first = end
        scf.yield_([])
    with ir.InsertionPoint(tail.else_block):
        fx.copy(atom, source, dest)
        scf.yield_([])


def _store_columns(atom, writer, source, dest, block_col, n, padded_n, bm, bn):
    if n == padded_n:
        fx.copy(atom, source, dest)
        return
    coords = fx.make_view(
        fx.make_int_tuple((0, block_col * bn)), fx.make_identity_layout((bm, bn))
    )
    _copy_valid_columns(atom, source, dest, writer.partition_D(coords), n, 1)


@flyc.kernel
def _dot_impl(
    a: fx.Tensor,
    b: fx.Tensor,
    scales: fx.Tensor,
    c: fx.Tensor,
    *,
    BLOCK_M: fx.Constexpr,
    BLOCK_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    ROTATED: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    TAIL_WIDTH: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
):
    # 1. One block spans all live rows and four output channels.
    k = fx.size(b.shape[1]).to_py_value() * fx.size(b.shape[3]).to_py_value()
    padded_n = fx.size(b.shape[0]).to_py_value() * fx.size(b.shape[2]).to_py_value()
    if fx.const_expr(b.shape.rank == 6):
        k *= fx.size(b.shape[5]).to_py_value()
        padded_n *= fx.size(b.shape[4]).to_py_value()
    logical_k = fx.size(a.shape[1]).to_py_value()
    n = fx.size(c.shape[1]).to_py_value()
    a_global_view = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_global_view = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_global_view = fx.rocdl.make_buffer_tensor(c, max_size=False)
    a_block_tiles = fx.flat_divide(a_global_view, (BLOCK_M, STAGE_K))
    b_block_tiles = _weight_tiles(b_global_view, BLOCK_N, STAGE_K)
    c_block_tiles = fx.flat_divide(c_global_view, (BLOCK_M, BLOCK_N))
    block_col = fx.block_idx.x
    c_block_view = fx.slice(c_block_tiles, (None, None, 0, block_col))
    wave = fx.thread_idx.x // WAVE_SIZE
    lane = fx.thread_idx.x % WAVE_SIZE

    # 2. Each lane loads K16. All four waves read the same A tile.
    # Two 128-bit copies fill an A vector, one fills the corresponding B vector.
    a_gmem_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(LEFT_CACHE_MODIFIER), fx.BFloat16
    )
    b_gmem_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(RIGHT_CACHE_MODIFIER), fx.Uint8
    )
    staging_value_layout = fx.make_ordered_layout((1, 16), (1, 0))
    a_staging_thread_layout = fx.make_ordered_layout((1, WAVE_SIZE), (1, 0))
    b_staging_thread_layout = fx.make_ordered_layout((BLOCK_N, WAVE_SIZE), (1, 0))
    a_staging_copy_tile, a_staging_copy_tv = fx.make_layout_tv(
        a_staging_thread_layout, staging_value_layout
    )
    b_staging_copy_tile, b_staging_copy_tv = fx.make_layout_tv(
        b_staging_thread_layout, staging_value_layout
    )
    a_global_copy_plan = fx.make_tiled_copy(
        a_gmem_load, a_staging_copy_tv, a_staging_copy_tile
    )
    b_global_copy_plan = fx.make_tiled_copy(
        b_gmem_load, b_staging_copy_tv, b_staging_copy_tile
    )
    a_global_thread_copy = a_global_copy_plan.get_slice(lane)
    b_global_thread_copy = b_global_copy_plan.get_slice(fx.thread_idx.x)
    a_block_model = fx.slice(a_block_tiles, (None, None, 0, 0))
    b_block_model = fx.slice(b_block_tiles, (None, None, 0, 0))
    a_thread_model = a_global_thread_copy.partition_S(a_block_model)
    b_thread_model = b_global_thread_copy.partition_S(b_block_model)
    a_staging_fragment = fx.make_fragment_like(a_thread_model)
    b_staging_fragment = fx.make_fragment_like(b_thread_model)

    # 3. Each wave accumulates one column with independent even and odd pairs.
    c_accum = fx.make_rmem_tensor(2 * BLOCK_M, fx.Float32)
    c_accum.fill(0)

    def load_stage(panel):
        a_block_view = fx.slice(a_block_tiles, (None, None, 0, panel))
        b_block_view = fx.slice(b_block_tiles, (None, None, block_col, panel))
        b_global_source = b_global_thread_copy.partition_S(b_block_view)
        _load_activations(
            a_gmem_load,
            a_global_thread_copy,
            a_block_view,
            a_staging_fragment,
            a_staging_copy_tv,
            a_staging_copy_tile,
            lane,
            panel,
            logical_k,
            k,
            BLOCK_M,
            STAGE_K,
            TAIL_WIDTH,
            LEFT_CACHE_MODIFIER,
        )
        fx.copy(b_gmem_load, b_global_source, b_staging_fragment)

    def pair_stage(base):
        for step in fx.range_constexpr(2):
            load_stage(base * 2 + step)
            words = b_staging_fragment.load().bitcast(fx.Uint32)
            for idx in fx.range_constexpr(4):
                left, right = _expand(words[idx], ROTATED)
                for row in fx.range_constexpr(BLOCK_M):
                    a_row = fx.slice(a_staging_fragment, (None, row, 0))
                    pairs = a_row.load().bitcast(fx.Uint32)
                    c_accum[2 * row] = _dot2(pairs[2 * idx], left, c_accum[2 * row])
                    c_accum[2 * row + 1] = _dot2(
                        pairs[2 * idx + 1], right, c_accum[2 * row + 1]
                    )

    count, remainder = divmod(k // (2 * STAGE_K), K_UNROLL)
    for base in range(count):
        for step in fx.range_constexpr(K_UNROLL):
            pair_stage(base * K_UNROLL + step)
    for step in fx.range_constexpr(remainder):
        pair_stage(count * K_UNROLL + step)

    # 4. The 32 lanes reduce K. Only lane zero of each wave stores its column.
    scale = _load_scales(scales, block_col, BLOCK_N, wave, BLOCK_N)
    c_store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
    c_thread_layout = fx.make_ordered_layout((1, BLOCK_N), (1, 0))
    c_value_layout = fx.make_ordered_layout((1, 1), (1, 0))
    c_copy_tile, c_copy_tv = fx.make_layout_tv(c_thread_layout, c_value_layout)
    c_store_copy_plan = fx.make_tiled_copy(c_store, c_copy_tv, c_copy_tile)
    c_store_thread_copy = c_store_copy_plan.get_slice(wave)
    c_global_destination = c_store_thread_copy.partition_D(c_block_view)
    c_registers = fx.make_fragment_like(c_global_destination)
    for row in fx.range_constexpr(BLOCK_M):
        total = c_accum[2 * row] + c_accum[2 * row + 1]
        for bit in fx.range_constexpr(5):
            total = total + fx.Float32(fx.gpu.shuffle_xor(total, 1 << bit, WAVE_SIZE))
        c_registers[row] = (total * scale[0]).to(fx.BFloat16)
    if lane == 0:
        _store_columns(
            c_store,
            c_store_thread_copy,
            c_registers,
            c_global_destination,
            block_col,
            n,
            padded_n,
            BLOCK_M,
            BLOCK_N,
        )


def _swizzle_shift(stage_k):
    # A K32 row has just two bits in its K8 vector index.
    shift = {32: 2, 64: 3, 128: 4}[stage_k]
    return shift


def _create_staging_views(
    shared,
    BLOCK_M,
    BLOCK_N,
    STAGE_K,
    SPLIT_K,
    LDS_BUFFER_STAGES,
    LDS_MODE,
    split_id,
    WAVE_GROUPS_N,
    group_n,
    private_a,
    direct_a,
    direct_b,
    model,
    arena,
):
    """A and decoded B share a K layout. Each split has its own buffer slots."""
    pitch = STAGE_K + 8 if LDS_MODE == "padding" else STAGE_K

    def panel(rows, groups, owner, offset=0):
        slot_stride = rows * pitch
        split_stride = LDS_BUFFER_STAGES * slot_stride
        layout = fx.make_layout(
            (groups * SPLIT_K, LDS_BUFFER_STAGES, rows, STAGE_K),
            (split_stride, slot_stride, pitch, 1),
        )
        if arena is None:
            storage = shared.allocate(
                fx.Array[fx.BFloat16, groups * SPLIT_K * split_stride, 16]
            ).peek()
            all_slots = storage.view(layout)
        else:
            all_slots = fx.make_view(fx.get_iter(arena) + offset, layout)
        first = fx.slice(all_slots, (owner * SPLIT_K + split_id, 0, None, None))
        if LDS_MODE == "swizzle":
            shift = _swizzle_shift(STAGE_K)
            swizzle = fx.static(fx.SwizzleType.get(min(3, shift), 3, shift))
            swizzled = fx.make_composed_layout(swizzle, 0, first.layout)
            first = fx.make_view(fx.get_iter(first), swizzled)
        return first, slot_stride

    # Direct operands use the BF16 model only to infer the WMMA layout.
    def register_model(rows):
        return fx.make_view(
            fx.get_iter(model), fx.make_layout((rows, STAGE_K), (STAGE_K, 1))
        ), 0

    a_view, a_stride = (
        register_model(BLOCK_M)
        if direct_a
        else panel(
            BLOCK_M, WAVE_GROUPS_N if private_a else 1, group_n if private_a else 0
        )
    )
    b_view, b_stride = (
        register_model(BLOCK_N)
        if direct_b
        else panel(
            BLOCK_N,
            WAVE_GROUPS_N,
            group_n,
            0 if direct_a else BLOCK_M * STAGE_K * LDS_BUFFER_STAGES,
        )
    )
    return a_view, b_view, a_stride, b_stride


def _lds_slot_view(first, slot, stride, slots):
    if slots == 1:
        return first
    return fx.make_view(fx.get_iter(first) + slot * stride, first.layout)


def _copy_threads(threads, rows, per_row):
    """Use whole waves that can publish a whole number of rows to LDS."""
    if rows * per_row <= threads:
        return rows * per_row
    for count in range(threads, 0, -WAVE_SIZE):
        if count % per_row == 0 and rows * per_row % count == 0:
            return count
    raise ValueError("no whole-wave partition for this copy")


def _irregular_width(width, extent):
    # Non-power-of-two groups can cross a panel inside a thread's copy.
    # An incomplete last group also needs bounded K16 loads.
    return (width & (width - 1)) != 0 or extent % width != 0


@flyc.jit
def _matmul_tile(
    a: fx.Tensor,
    b: fx.Tensor,
    scales: fx.Tensor,
    c: fx.Tensor,
    partials_global,
    counters,
    shared,
    arena,
    block_row,
    physical_col,
    *,
    BLOCK_M: fx.Constexpr,
    BLOCK_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    ROTATED: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    TAIL_WIDTH: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    ACCUMULATION_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    WAVE_GROUPS_N: fx.Constexpr,
    OPERAND_PATH: fx.Constexpr,
    PREFETCH: fx.Constexpr,
    GRID_SPLIT: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    LDS_BUFFER_STAGES: fx.Constexpr,
    LDS_MODE: fx.Constexpr,
    OVERLAP: fx.Constexpr,
    DECODE_ORDER: fx.Constexpr,
    STAGGER_K: fx.Constexpr,
):
    THREADS_PER_SPLIT = WAVE_SIZE * WAVES_M * WAVES_N
    GROUP_TILE_N = BLOCK_N // WAVE_GROUPS_N
    PRIVATE_A = OPERAND_PATH == "private"
    A_WORKERS = THREADS_PER_SPLIT if PRIVATE_A else THREADS_PER_SPLIT * WAVE_GROUPS_N
    # Even when B stays in registers, only assign complete rows to
    # the waves that publish shared A.
    A_THREADS = _copy_threads(A_WORKERS, BLOCK_M, STAGE_K // 8)
    k = fx.size(b.shape[1]).to_py_value() * fx.size(b.shape[3]).to_py_value()
    padded_n = fx.size(b.shape[0]).to_py_value() * fx.size(b.shape[2]).to_py_value()
    if fx.const_expr(b.shape.rank == 6):
        k *= fx.size(b.shape[5]).to_py_value()
        padded_n *= fx.size(b.shape[4]).to_py_value()
    logical_k = fx.size(a.shape[1]).to_py_value()
    n = fx.size(c.shape[1]).to_py_value()
    per_channel = fx.size(scales.shape).to_py_value() != 1

    # A 48-, 144- or 320-column tile can straddle weight panels.
    # Round only the grid. The buffer descriptor still bounds loads to B.
    PANEL_N = fx.size(b.shape[2]).to_py_value()
    CROSS = (
        OPERAND_PATH in ("shared", "a_registers")
        and STAGE_K % 32 == 0
        and DECODE_ORDER != "k8"
        and b.shape.rank == 4
        and PANEL_N in (64, 128, 256)
        and fx.size(b.shape[3]).to_py_value() == 32
        and _irregular_width(GROUP_TILE_N, padded_n)
    )
    if fx.const_expr(CROSS):
        padded_n = (padded_n + BLOCK_N - 1) // BLOCK_N * BLOCK_N

    # 1. Interpret persistent B panels as logical tiles. A and B share the K axis.
    a_global_view = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_global_view = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_global_view = fx.rocdl.make_buffer_tensor(c, max_size=False)
    c_block_tiles = fx.flat_divide(c_global_view, (BLOCK_M, GROUP_TILE_N))

    # 2. The launch has assigned each block its row and physical column.
    if fx.const_expr(GRID_SPLIT):
        group_n = fx.thread_idx.x // THREADS_PER_SPLIT
        block_col = physical_col * WAVE_GROUPS_N + group_n
        split_id = fx.block_idx.z
    elif fx.const_expr(WAVE_GROUPS_N == 1):
        group_n = 0
        block_col = physical_col
        split_id = fx.thread_idx.x // THREADS_PER_SPLIT
    else:
        group_n = fx.thread_idx.x // (THREADS_PER_SPLIT * SPLIT_K)
        block_col = physical_col * WAVE_GROUPS_N + group_n
        split_id = (fx.thread_idx.x // THREADS_PER_SPLIT) % SPLIT_K
    c_block_view = fx.slice(c_block_tiles, (None, None, block_row, block_col))
    thread = fx.thread_idx.x % THREADS_PER_SPLIT
    a_worker = thread if PRIVATE_A else group_n * THREADS_PER_SPLIT + thread
    a_thread = a_worker % A_THREADS if A_THREADS < A_WORKERS else a_worker
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def lds_barrier():
        if fx.const_expr(PRIVATE_A and THREADS_PER_SPLIT == WAVE_SIZE):
            fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Subgroup)
        else:
            fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    # 3. WMMA owns the accumulator and determines both operand fragments.
    mma_atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, MMA_K, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(
        mma_atom, fx.make_layout((WAVES_M, WAVES_N, 1), (1, WAVES_M, 0))
    )
    thread_mma = mma.thr_slice(thread)
    c_accum = thread_mma.make_fragment_C(c_block_view)
    c_accum.fill(0)

    # On long reductions, add short WMMA partials in FP32 to limit the
    # rounding error of a long dependency chain. Each split runs its own sum.
    if fx.const_expr(ACCUMULATION_K):
        running = thread_mma.make_fragment_C(c_block_view)
        running.fill(0)

    def combine_chunk():
        for idx in fx.range_constexpr(fx.size(c_accum.shape).to_py_value()):
            running[idx] = running[idx] + c_accum[idx]
        c_accum.fill(0)

    def run_groups(groups, body):
        if fx.const_expr(ACCUMULATION_K):
            chunk = ACCUMULATION_K // (K_UNROLL * STAGE_K)
            cycles, left = divmod(groups, chunk)
            for part in range(cycles):
                for within in range(chunk):
                    for step in fx.range_constexpr(K_UNROLL):
                        body((part * chunk + within) * K_UNROLL + step)
                combine_chunk()
            if fx.const_expr(left > 0):
                for group in range(left):
                    for step in fx.range_constexpr(K_UNROLL):
                        body((cycles * chunk + group) * K_UNROLL + step)
        else:
            for group in range(groups):
                for step in fx.range_constexpr(K_UNROLL):
                    body(group * K_UNROLL + step)

    def decode_direct(codes_tile, b_r_tile):
        for col in fx.range_constexpr(GROUP_TILE_N // (16 * WAVES_N)):
            codes = fx.slice(codes_tile, (None, col, 0))
            words = codes.load().bitcast(fx.Uint32)
            x0, x1 = _expand(words[0], ROTATED)
            x2, x3 = _expand(words[1], ROTATED)
            x4, x5 = _expand(words[2], ROTATED)
            x6, x7 = _expand(words[3], ROTATED)
            dest = fx.slice(b_r_tile, (None, col, 0))
            dest.store(
                Vector.from_elements(
                    [x0, x1, x2, x3, x4, x5, x6, x7], fx.Uint32
                ).bitcast(fx.BFloat16)
            )

    if fx.const_expr(OPERAND_PATH == "registers"):
        # One wave owns a complete group per split. Both half-waves need
        # the same K16 input. Let the MMA partition select the replicated rows.
        a_steps = fx.flat_divide(a_global_view, (BLOCK_M, MMA_K))
        b_steps = _weight_tiles(b_global_view, GROUP_TILE_N, MMA_K)
        a_model = fx.slice(a_steps, (None, None, 0, 0))
        # Only the BF16 shape and type are needed to allocate the B fragment.
        b_model = fx.make_view(
            fx.get_iter(a_global_view),
            fx.make_layout((GROUP_TILE_N, MMA_K), (MMA_K, 1)),
        )
        a_r_tile = thread_mma.make_fragment_A(a_model)
        b_r_tile = thread_mma.make_fragment_B(b_model)
        a_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(LEFT_CACHE_MODIFIER), fx.BFloat16
        )
        b_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
        read_a = fx.make_tiled_copy_A(a_atom, mma).get_slice(thread)
        read_b = fx.make_tiled_copy_B(b_atom, mma).get_slice(thread)
        a_dest = read_a.retile(a_r_tile)
        b_codes = fx.make_rmem_tensor(b_r_tile.layout, fx.Uint8)
        b_dest = read_b.retile(b_codes)

        def compute_direct(stage):
            for step in fx.range_constexpr(STAGE_K // MMA_K):
                panel = (stage * SPLIT_K + split_id) * (STAGE_K // MMA_K) + step
                a_step = fx.slice(a_steps, (None, None, block_row, panel))
                b_step = fx.slice(b_steps, (None, None, block_col, panel))
                fx.copy(a_atom, read_a.partition_S(a_step), a_dest)
                fx.copy(b_atom, read_b.partition_S(b_step), b_dest)
                decode_direct(b_codes, b_r_tile)
                fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)

        stages = k // (STAGE_K * SPLIT_K)
        if fx.const_expr(PREFETCH == "none"):
            groups, tail = divmod(stages, K_UNROLL)
            run_groups(groups, compute_direct)
            for step in fx.range_constexpr(tail):
                compute_direct(groups * K_UNROLL + step)
        else:
            # Only packed bytes occupy the B lookahead fragment. Preserve
            # the K16 order of each split when stepping across a stage boundary.
            next_b = fx.make_fragment_like(b_codes)
            b_next_dest = read_b.retile(next_b)
            next_a = fx.make_fragment_like(a_r_tile)
            a_next_dest = read_a.retile(next_a)
            move_b = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Uint8)
            move_a = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)

            def panel_id(stage, step):
                return (stage * SPLIT_K + split_id) * (STAGE_K // MMA_K) + step

            def fetch(panel):
                b_step = fx.slice(b_steps, (None, None, block_col, panel))
                fx.copy(b_atom, read_b.partition_S(b_step), b_next_dest)
                if fx.const_expr(PREFETCH == "both"):
                    a_step = fx.slice(a_steps, (None, None, block_row, panel))
                    fx.copy(a_atom, read_a.partition_S(a_step), a_next_dest)

            def advance_direct(stage, step, has_next):
                fx.copy(move_b, next_b, b_codes)
                if fx.const_expr(PREFETCH == "both"):
                    fx.copy(move_a, next_a, a_r_tile)
                else:
                    a_step = fx.slice(
                        a_steps, (None, None, block_row, panel_id(stage, step))
                    )
                    fx.copy(a_atom, read_a.partition_S(a_step), a_dest)
                if fx.const_expr(has_next):
                    if fx.const_expr(step + 1 == STAGE_K // MMA_K):
                        fetch(panel_id(stage + 1, 0))
                    else:
                        fetch(panel_id(stage, step + 1))
                decode_direct(b_codes, b_r_tile)
                fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)

            def step_stage(stage):
                for step in fx.range_constexpr(STAGE_K // MMA_K):
                    advance_direct(stage, step, True)

            fetch(panel_id(0, 0))
            groups, tail = divmod(stages - 1, K_UNROLL)
            run_groups(groups, step_stage)
            for step in fx.range_constexpr(tail):
                step_stage(groups * K_UNROLL + step)
            for step in fx.range_constexpr(STAGE_K // MMA_K):
                advance_direct(stages - 1, step, step + 1 < STAGE_K // MMA_K)
    else:
        A_PER_STEP = OPERAND_PATH == "a_step"
        DIRECT_A = OPERAND_PATH == "a_registers" or A_PER_STEP
        DIRECT_B = OPERAND_PATH == "b_registers"
        a_block_tiles = fx.flat_divide(a_global_view, (BLOCK_M, STAGE_K))
        if fx.const_expr(CROSS):
            b_vectors = fx.make_view(
                fx.get_iter(b_global_view),
                fx.make_layout((16, k * padded_n // 16), (1, 16)),
            )
        else:
            b_block_tiles = _weight_tiles(b_global_view, GROUP_TILE_N, STAGE_K)
        a_lds_view, b_lds_view, a_slot_stride, b_slot_stride = _create_staging_views(
            shared,
            BLOCK_M,
            GROUP_TILE_N,
            STAGE_K,
            1 if GRID_SPLIT else SPLIT_K,
            LDS_BUFFER_STAGES,
            LDS_MODE,
            0 if GRID_SPLIT else split_id,
            WAVE_GROUPS_N,
            group_n,
            PRIVATE_A,
            DIRECT_A,
            DIRECT_B,
            a_global_view,
            arena,
        )
        a_gmem_load = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(LEFT_CACHE_MODIFIER), fx.BFloat16
        )
        B_LOAD_K = 8 if DECODE_ORDER == "k8" else 16
        if fx.const_expr(B_LOAD_K == 8):
            b_gmem_load = fx.make_copy_atom(
                fx.rocdl.BufferCopy64b(RIGHT_CACHE_MODIFIER), fx.Uint8
            )
        else:
            b_gmem_load = fx.make_copy_atom(
                fx.rocdl.BufferCopy128b(RIGHT_CACHE_MODIFIER), fx.Uint8
            )
        lds_store = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)

        # 4. A thread moves eight contiguous BF16 values on both sides of the copy.
        if fx.const_expr(not DIRECT_A):
            a_staging_thread_layout = fx.make_ordered_layout(
                (A_THREADS // (STAGE_K // 8), STAGE_K // 8), (1, 0)
            )
            a_staging_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
            a_staging_copy_tile, a_staging_copy_tv = fx.make_layout_tv(
                a_staging_thread_layout, a_staging_value_layout
            )
            a_global_copy_plan = fx.make_tiled_copy(
                a_gmem_load, a_staging_copy_tv, a_staging_copy_tile
            )
            a_global_thread_copy = a_global_copy_plan.get_slice(a_thread)
            a_staging_copy_plan = fx.make_tiled_copy(
                lds_store, a_staging_copy_tv, a_staging_copy_tile
            )
            a_thread_staging_copy = a_staging_copy_plan.get_slice(a_thread)
            a_lds_destination = a_thread_staging_copy.partition_D(a_lds_view)
            a_staging_fragment = fx.make_fragment_like(a_lds_destination)
            a_global_destination = a_global_thread_copy.retile(a_staging_fragment)

        else:
            a_global_thread_copy = fx.make_tiled_copy_A(a_gmem_load, mma).get_slice(
                thread
            )
            if fx.const_expr(A_PER_STEP):
                a_steps = fx.flat_divide(a_global_view, (BLOCK_M, MMA_K))
            else:
                a_staging_fragment = thread_mma.make_fragment_A(a_lds_view)
                a_global_destination = a_global_thread_copy.retile(a_staging_fragment)
                a_current = fx.make_fragment_like(a_staging_fragment)
                a_repeat = BLOCK_M // (16 * WAVES_M)
                a_chunks = fx.flat_divide(a_current, (MMA_K, a_repeat, 1))

        # 5. A K8 load makes one BF16 store, a K16 load makes two.
        # Narrower vectors give all 512 threads distinct work for N128 K32.
        if fx.const_expr(not DIRECT_B):
            B_COPY_THREADS = _copy_threads(
                THREADS_PER_SPLIT, GROUP_TILE_N, STAGE_K // B_LOAD_K
            )
            b_thread = thread % B_COPY_THREADS
            b_staging_thread_layout = fx.make_ordered_layout(
                (B_COPY_THREADS // (STAGE_K // B_LOAD_K), STAGE_K // B_LOAD_K), (1, 0)
            )
            b_staging_value_layout = fx.make_ordered_layout((1, B_LOAD_K), (1, 0))
            b_staging_copy_tile, b_staging_copy_tv = fx.make_layout_tv(
                b_staging_thread_layout, b_staging_value_layout
            )
            b_global_copy_plan = fx.make_tiled_copy(
                b_gmem_load, b_staging_copy_tv, b_staging_copy_tile
            )
            b_global_thread_copy = b_global_copy_plan.get_slice(b_thread)
            b_staging_copy_plan = fx.make_tiled_copy(
                lds_store, b_staging_copy_tv, b_staging_copy_tile
            )
            b_thread_staging_copy = b_staging_copy_plan.get_slice(b_thread)
            # The model tile supplies only the shape. load_stage selects the live panel.
            if fx.const_expr(CROSS):
                b_block_model = fx.make_view(
                    fx.get_iter(b_global_view),
                    fx.make_layout((GROUP_TILE_N, STAGE_K), (STAGE_K, 1)),
                )
            else:
                b_block_model = fx.slice(b_block_tiles, (None, None, 0, 0))
            b_thread_model = b_global_thread_copy.partition_S(b_block_model)
            b_code_fragment = fx.make_fragment_like(b_thread_model)
            b_lds_destination = b_thread_staging_copy.partition_D(b_lds_view)
            b_staging_fragment = fx.make_fragment_like(b_lds_destination)
            B_CHUNKS = fx.size(b_code_fragment.shape).to_py_value() // 8
            b_staging_halves = fx.flat_divide(b_staging_fragment, (8, 1, 1))

        else:
            b_global_thread_copy = fx.make_tiled_copy_B(b_gmem_load, mma).get_slice(
                thread
            )
            b_model = thread_mma.make_fragment_B(b_lds_view)
            b_code_fragment = fx.make_rmem_tensor(b_model.layout, fx.Uint8)
            b_global_destination = b_global_thread_copy.retile(b_code_fragment)
            b_current = fx.make_fragment_like(b_code_fragment)
            b_repeat = GROUP_TILE_N // (16 * WAVES_N)
            b_chunks = fx.flat_divide(b_current, (MMA_K, b_repeat, 1))
        # 6. Partition each LDS panel into the K16 fragments owned by WMMA.
        a_lds_k_tiles = fx.flat_divide(a_lds_view, (BLOCK_M, MMA_K))
        b_lds_k_tiles = fx.flat_divide(b_lds_view, (GROUP_TILE_N, MMA_K))
        a_mma_lds_view = fx.slice(a_lds_k_tiles, (None, None, 0, 0))
        a_r_tile = thread_mma.make_fragment_A(a_mma_lds_view)
        b_mma_lds_view = fx.slice(b_lds_k_tiles, (None, None, 0, 0))
        b_r_tile = thread_mma.make_fragment_B(b_mma_lds_view)
        lds_load = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        a_lds2reg_copy_plan = fx.make_tiled_copy_A(lds_load, mma)
        a_lds2reg_thread_copy = a_lds2reg_copy_plan.get_slice(thread)
        b_lds2reg_copy_plan = fx.make_tiled_copy_B(lds_load, mma)
        b_lds2reg_thread_copy = b_lds2reg_copy_plan.get_slice(thread)
        a_r_destination = a_lds2reg_thread_copy.retile(a_r_tile)
        b_r_destination = b_lds2reg_thread_copy.retile(b_r_tile)

        if fx.const_expr(A_PER_STEP):
            a_step_dest = a_global_thread_copy.retile(a_r_tile)

        def panel_index(stage):
            # Adjacent columns start at different K panels. One wrap suffices.
            if fx.const_expr(STAGGER_K > 0 and k >= 16 * STAGGER_K):
                first = (physical_col % 16) * (STAGGER_K // STAGE_K)
                count = k // STAGE_K
                index = stage + first
                panel = (index < count).select(index, index - count)
            else:
                panel = stage * SPLIT_K + split_id
            return panel

        # Keep the following panel in registers while computing the current
        # one and expanding the next. The number of LDS slots is unchanged.
        last = k // (STAGE_K * SPLIT_K) - 1
        LOOKAHEAD = PREFETCH != "none" and last > 0
        if fx.const_expr(LOOKAHEAD):
            future_b = fx.make_fragment_like(b_code_fragment)
            if fx.const_expr(PREFETCH == "both"):
                future_a = fx.make_fragment_like(a_staging_fragment)
                future_a_view = a_global_thread_copy.retile(future_a)

        def load_activation_tile(panel, destination):
            view = fx.slice(a_block_tiles, (None, None, block_row, panel))
            if fx.const_expr(DIRECT_A):
                fx.copy(
                    a_gmem_load,
                    a_global_thread_copy.partition_S(view),
                    destination,
                )
            else:
                _load_activations(
                    a_gmem_load,
                    a_global_thread_copy,
                    view,
                    destination,
                    a_staging_copy_tv,
                    a_staging_copy_tile,
                    a_thread,
                    panel,
                    logical_k,
                    k,
                    BLOCK_M,
                    STAGE_K,
                    TAIL_WIDTH,
                    LEFT_CACHE_MODIFIER,
                )

        def load_codes(panel, destination):
            if fx.const_expr(CROSS):
                # Address K16 vectors in [N/P,K/32,P,2,16]. Row-to-panel
                # carries vary per lane and cannot use the regular affine tile.
                width = STAGE_K // 16
                step = B_COPY_THREADS // width
                first = block_col * GROUP_TILE_N + b_thread // width
                col = b_thread % width
                k_pos = panel * (width * PANEL_N) + (col // 2) * (2 * PANEL_N) + col % 2
                for idx in fx.range_constexpr(GROUP_TILE_N // step):
                    row = first + idx * step
                    base = (row // PANEL_N) * (k * PANEL_N // 16)
                    pos = base + (row % PANEL_N) * 2 + k_pos
                    source = fx.slice(b_vectors, (None, pos))
                    dest = fx.slice(destination, (None, idx, 0))
                    fx.copy(b_gmem_load, source, dest)
            else:
                view = fx.slice(b_block_tiles, (None, None, block_col, panel))
                fx.copy(
                    b_gmem_load, b_global_thread_copy.partition_S(view), destination
                )

        def load_stage(stage, future):
            panel = panel_index(stage)
            if fx.const_expr(future):
                load_codes(panel, future_b)
                if fx.const_expr(PREFETCH == "both"):
                    load_activation_tile(panel, future_a_view)
            else:
                if fx.const_expr(DIRECT_B):
                    load_codes(panel, b_global_destination)
                else:
                    load_codes(panel, b_code_fragment)
                if fx.const_expr(not A_PER_STEP):
                    load_activation_tile(panel, a_global_destination)

        def decode_half(chunk):
            vector, half = divmod(chunk, B_LOAD_K // 8)
            b_vector = fx.slice(b_code_fragment, (None, vector, 0))
            words = b_vector.load().bitcast(fx.Uint32)
            x0, x1 = _expand(words[2 * half], ROTATED)
            y0, y1 = _expand(words[2 * half + 1], ROTATED)
            result = Vector.from_elements([x0, x1, y0, y1], fx.Uint32).bitcast(
                fx.BFloat16
            )
            b_half = fx.slice(b_staging_halves, (None, 0, 0, half, vector, 0))
            b_half.store(result)

        def decode_during_step(step):
            # Partition the next load over K16 steps without changing K order.
            steps = STAGE_K // MMA_K
            chunks = B_CHUNKS
            if fx.const_expr(DECODE_ORDER == "late" or DECODE_ORDER == "mid"):
                steps = steps // 2
                step = step - steps
            if fx.const_expr(DECODE_ORDER == "word"):
                # Expand four bytes at a time, half the original chunk size.
                parts = fx.flat_divide(b_staging_fragment, (4, 1, 1))
                for idx in fx.range_constexpr(
                    step * 2 * chunks // steps, (step + 1) * 2 * chunks // steps
                ):
                    vector, word = divmod(idx, 4)
                    codes = fx.slice(b_code_fragment, (None, vector, 0))
                    x, y = _expand(codes.load().bitcast(fx.Uint32)[word], ROTATED)
                    values = Vector.from_elements([x, y], fx.Uint32).bitcast(
                        fx.BFloat16
                    )
                    dest = fx.slice(parts, (None, 0, 0, word, vector, 0))
                    dest.store(values)
            else:
                if fx.const_expr(step >= 0):
                    for chunk in fx.range_constexpr(
                        step * chunks // steps, (step + 1) * chunks // steps
                    ):
                        decode_half(chunk)

        def decode_all():
            for chunk in fx.range_constexpr(B_CHUNKS):
                decode_half(chunk)

        move_codes = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Uint8)

        def publish_stage(slot):
            if fx.const_expr(OPERAND_PATH == "a_registers"):
                fx.copy(lds_store, a_staging_fragment, a_current)
            elif fx.const_expr(not DIRECT_A):
                a_slot_destination = _lds_slot_view(
                    a_lds_destination, slot, a_slot_stride, LDS_BUFFER_STAGES
                )
                if fx.const_expr(A_THREADS < A_WORKERS):
                    if a_worker < A_THREADS:
                        fx.copy(lds_store, a_staging_fragment, a_slot_destination)
                        if fx.const_expr(DIRECT_B):
                            fx.memory_fence(
                                syncscope="workgroup",
                                ordering=fx.AtomicOrdering.Release,
                            )
                else:
                    fx.copy(lds_store, a_staging_fragment, a_slot_destination)
            if fx.const_expr(DIRECT_B):
                fx.copy(move_codes, b_code_fragment, b_current)
            else:
                b_slot_destination = _lds_slot_view(
                    b_lds_destination, slot, b_slot_stride, LDS_BUFFER_STAGES
                )
                if fx.const_expr(B_COPY_THREADS < THREADS_PER_SPLIT):
                    if thread < B_COPY_THREADS:
                        fx.copy(lds_store, b_staging_fragment, b_slot_destination)
                        if fx.const_expr(DIRECT_A):
                            # With no unconditional A store, the last LDS write
                            # can still be pending at the workgroup barrier.
                            # Release it on the publishing waves before merging.
                            fx.memory_fence(
                                syncscope="workgroup",
                                ordering=fx.AtomicOrdering.Release,
                            )
                else:
                    fx.copy(lds_store, b_staging_fragment, b_slot_destination)
            lds_barrier()

        def compute_stage(stage, has_next):
            slot = stage % LDS_BUFFER_STAGES
            if fx.const_expr(A_PER_STEP):
                first_step = panel_index(stage) * (STAGE_K // MMA_K)
            if fx.const_expr(not DIRECT_A):
                a_panel = _lds_slot_view(
                    a_lds_k_tiles, slot, a_slot_stride, LDS_BUFFER_STAGES
                )
            if fx.const_expr(not DIRECT_B):
                b_panel = _lds_slot_view(
                    b_lds_k_tiles, slot, b_slot_stride, LDS_BUFFER_STAGES
                )
            for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
                if fx.const_expr(A_PER_STEP):
                    # Limit the live activation fragment to the current K16.
                    a_step = fx.slice(
                        a_steps, (None, None, block_row, first_step + inner_k)
                    )
                    fx.copy(
                        a_gmem_load,
                        a_global_thread_copy.partition_S(a_step),
                        a_step_dest,
                    )
                elif fx.const_expr(DIRECT_A):
                    a_chunk = fx.slice(a_chunks, (None, None, None, 0, 0, inner_k))
                    fx.copy(lds_load, a_chunk, a_r_tile)
                else:
                    a_step = fx.slice(a_panel, (None, None, 0, inner_k))
                    fx.copy(
                        lds_load,
                        a_lds2reg_thread_copy.partition_S(a_step),
                        a_r_destination,
                    )
                if fx.const_expr(DIRECT_B):
                    b_chunk = fx.slice(b_chunks, (None, None, None, 0, 0, inner_k))
                    decode_direct(b_chunk, b_r_tile)
                else:
                    b_step = fx.slice(b_panel, (None, None, 0, inner_k))
                    fx.copy(
                        lds_load,
                        b_lds2reg_thread_copy.partition_S(b_step),
                        b_r_destination,
                    )
                if fx.const_expr(
                    has_next
                    and DECODE_ORDER == "mid"
                    and inner_k == STAGE_K // (2 * MMA_K)
                ):
                    # Keep conversion of the next panel behind the first half of the WMMA work.
                    fx.rocdl.sched_barrier(0)
                if fx.const_expr(
                    has_next and OVERLAP and not DIRECT_B and DECODE_ORDER != "post"
                ):
                    decode_during_step(inner_k)
                fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)
                if fx.const_expr(
                    has_next and OVERLAP and not DIRECT_B and DECODE_ORDER == "post"
                ):
                    decode_during_step(inner_k)
                if fx.const_expr(SPLIT_K > 1 or (not has_next and OVERLAP)):
                    fx.rocdl.sched_barrier(0)

        # 7. Prime LDS, overlap loads and conversion with WMMA, then drain.
        # A single slot needs a read barrier before it can be overwritten.
        load_stage(0, False)
        if fx.const_expr(LOOKAHEAD):
            fx.rocdl.sched_barrier(0)
            load_stage(1, True)
        if fx.const_expr(not DIRECT_B):
            decode_all()
        publish_stage(0)

        def advance(stage, has_future):
            if fx.const_expr(LOOKAHEAD):
                fx.copy(move_codes, future_b, b_code_fragment)
                if fx.const_expr(PREFETCH == "both"):
                    fx.copy(lds_store, future_a, a_staging_fragment)
                else:
                    load_activation_tile(panel_index(stage + 1), a_global_destination)
                    fx.rocdl.sched_barrier(0)
                if fx.const_expr(has_future):
                    load_stage(stage + 2, True)
            else:
                load_stage(stage + 1, False)
            if fx.const_expr(OVERLAP or SPLIT_K > 1):
                fx.rocdl.sched_barrier(0)
            compute_stage(stage, True)
            if fx.const_expr(not OVERLAP and not DIRECT_B):
                decode_all()
            if fx.const_expr(LDS_BUFFER_STAGES == 1):
                lds_barrier()
            publish_stage((stage + 1) % LDS_BUFFER_STAGES)

        # Drain the prefetched panel without issuing a load past the end of K.
        stop = last - 1 if LOOKAHEAD else last
        groups, tail = divmod(stop, K_UNROLL)

        def step_stage(stage):
            advance(stage, True)

        run_groups(groups, step_stage)
        for step in fx.range_constexpr(tail):
            advance(groups * K_UNROLL + step, True)
        if fx.const_expr(LOOKAHEAD):
            advance(last - 1, False)
        compute_stage(last, False)

    if fx.const_expr(ACCUMULATION_K):
        for idx in fx.range_constexpr(fx.size(c_accum.shape).to_py_value()):
            c_accum[idx] = running[idx] + c_accum[idx]

    # 8. The C copy follows the MMA accumulator's channel and row ownership.
    def store_output():
        # The identity tensor gives the actual (row, channel) of each C slot.
        coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((BLOCK_M, GROUP_TILE_N))
        )
        owned = thread_mma.partition_C(coordinates)
        owner = fx.get_scalar(owned[0][1])
        values = fx.size(c_accum.shape[0]).to_py_value()
        rows = fx.size(c_accum.shape[1]).to_py_value()
        columns = fx.size(c_accum.shape[2]).to_py_value()
        multipliers = _load_scales(
            scales, block_col, GROUP_TILE_N, owner, GROUP_TILE_N // columns
        )
        c_registers = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
        for j in fx.range_constexpr(columns):
            scale = multipliers[j if per_channel else 0]
            for i in fx.range_constexpr(rows):
                for v in fx.range_constexpr(values):
                    c_registers[v, i, j] = (c_accum[v, i, j] * scale).to(fx.BFloat16)
        c_store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        c_store_copy_plan = fx.make_tiled_copy_C(c_store, mma)
        c_store_thread_copy = c_store_copy_plan.get_slice(thread)
        c_register_source = c_store_thread_copy.retile(c_registers)
        c_global_destination = c_store_thread_copy.partition_D(c_block_view)
        _store_columns(
            c_store,
            c_store_thread_copy,
            c_register_source,
            c_global_destination,
            block_col,
            n,
            padded_n,
            BLOCK_M,
            GROUP_TILE_N,
        )

    # 9. Inter-block splits publish disjoint planes, then the last arriving
    # lane reduces its own slots. No block waits for a peer to be scheduled.
    if fx.const_expr(GRID_SPLIT):
        flat_group_id = block_row * (padded_n // GROUP_TILE_N) + block_col
        ACCUMULATOR_VALUES = fx.size(c_accum.shape).to_py_value()
        # Publish each thread's FP32 slots to the group's distinct split plane.
        tile_values = BLOCK_M * GROUP_TILE_N
        thread_offset = thread * ACCUMULATOR_VALUES
        partial_offset = (
            flat_group_id * SPLIT_K + split_id
        ) * tile_values + thread_offset
        partial_view = fx.make_view(
            fx.get_iter(partials_global) + partial_offset, c_accum.layout
        )
        copy_128b_f32 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        fx.copy(copy_128b_f32, c_accum, partial_view)

        # One counter per (output tile, thread), shared by its split-K peers.
        # AcqRel publishes this thread's stores and acquires all earlier arrivals.
        counter_ptr = fx.get_iter(counters) + flat_group_id * THREADS_PER_SPLIT + thread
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
                    fx.get_iter(partials_global) + source_offset, c_accum.layout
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
    elif fx.const_expr(SPLIT_K == 1):
        store_output()
    else:
        # Each thread publishes its FP32 fragment in a private [part, thread] row.
        count = fx.size(c_accum.shape).to_py_value()
        part_size = THREADS_PER_SPLIT * count
        scratch = shared.allocate(
            fx.Array[fx.Float32, WAVE_GROUPS_N * SPLIT_K * part_size, 16]
        ).peek()
        groups = scratch.view(
            fx.make_layout(
                (WAVE_GROUPS_N, SPLIT_K, THREADS_PER_SPLIT, count),
                (SPLIT_K * part_size, part_size, count, 1),
            )
        )
        partials = fx.slice(groups, (group_n, None, None, None))
        exchange = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        part_thread_layout = fx.make_ordered_layout((THREADS_PER_SPLIT, 1), (1, 0))
        part_value_layout = fx.make_ordered_layout((1, count), (1, 0))
        part_copy_tile, part_copy_tv = fx.make_layout_tv(
            part_thread_layout, part_value_layout
        )
        part_copy_plan = fx.make_tiled_copy(exchange, part_copy_tv, part_copy_tile)
        part_thread_copy = part_copy_plan.get_slice(thread)
        part_view = fx.slice(partials, (split_id, None, None))
        part_destination = part_thread_copy.partition_D(part_view)
        # Preserve register order across all M repeats of this lane's fragment.
        part_source = fx.make_view(fx.get_iter(c_accum), part_destination.layout)
        fx.copy(exchange, part_source, part_destination)
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

        def reduce_and_store():
            c_partial = fx.make_fragment_like(c_accum)
            c_partial_destination = fx.make_view(
                fx.get_iter(c_partial), part_destination.layout
            )
            for part in fx.range_constexpr(1, SPLIT_K):
                peer_view = fx.slice(partials, (part, None, None))
                peer_source = part_thread_copy.partition_S(peer_view)
                fx.copy(exchange, peer_source, c_partial_destination)
                for idx in fx.range_constexpr(count):
                    c_accum[idx] = c_accum[idx] + c_partial[idx]
            store_output()

        if split_id == 0:
            reduce_and_store()


@flyc.jit
def _launch_matmul_fp8(
    a: fx.Tensor,
    b: fx.Tensor,
    scales: fx.Tensor,
    c: fx.Tensor,
    partials_global,
    counters,
    stream: fx.Stream,
    *,
    BLOCK_M: fx.Constexpr,
    BLOCK_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    ROTATED: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    TAIL_WIDTH: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    ACCUMULATION_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    WAVE_GROUPS_N: fx.Constexpr,
    OPERAND_PATH: fx.Constexpr,
    PREFETCH: fx.Constexpr,
    GRID_SPLIT: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    LDS_BUFFER_STAGES: fx.Constexpr,
    LDS_MODE: fx.Constexpr,
    OVERLAP: fx.Constexpr,
    DECODE_ORDER: fx.Constexpr,
    STAGGER_K: fx.Constexpr,
    EDGE_START: fx.Constexpr,
    EDGE_M: fx.Constexpr,
    EDGE_N: fx.Constexpr,
    DOT: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.size(b.shape[0]).to_py_value() * fx.size(b.shape[2]).to_py_value()
    if fx.const_expr(b.shape.rank == 6):
        n *= fx.size(b.shape[4]).to_py_value()
    THREADS_PER_SPLIT = WAVE_SIZE * WAVES_M * WAVES_N
    THREADS_PER_BLOCK = (
        THREADS_PER_SPLIT * (1 if GRID_SPLIT else SPLIT_K) * WAVE_GROUPS_N
    )
    if fx.const_expr(EDGE_START):
        columns = EDGE_START // BLOCK_N + ((n - EDGE_START) // EDGE_N) * (
            BLOCK_M // EDGE_M
        )
    else:
        columns = (n + BLOCK_N - 1) // BLOCK_N * GROUP_M
    grid = (
        columns,
        fx.ceildiv(m, BLOCK_M * GROUP_M),
        SPLIT_K if GRID_SPLIT else 1,
    )
    block = (THREADS_PER_BLOCK, 1, 1)
    if fx.const_expr(DOT):
        _dot_impl(
            a,
            b,
            scales,
            c,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            STAGE_K=STAGE_K,
            ROTATED=ROTATED,
            LEFT_CACHE_MODIFIER=LEFT_CACHE_MODIFIER,
            RIGHT_CACHE_MODIFIER=RIGHT_CACHE_MODIFIER,
            TAIL_WIDTH=TAIL_WIDTH,
            K_UNROLL=K_UNROLL,
        ).launch(grid=grid, block=block, stream=stream)
    else:

        @flyc.kernel
        def _matmul_fp8(
            a: fx.Tensor,
            b: fx.Tensor,
            scales: fx.Tensor,
            c: fx.Tensor,
            partials_global,
            counters,
        ):
            shared = fx.SharedAllocator()
            # Each block takes only one path. Both shapes fit in the same
            # LDS allocation, sized for the larger interior tile.
            if fx.const_expr(EDGE_START):
                rows = BLOCK_N + (0 if OPERAND_PATH == "a_registers" else BLOCK_M)
                size = rows * STAGE_K * LDS_BUFFER_STAGES
                storage = shared.allocate(fx.Array[fx.BFloat16, size, 16]).peek()
                arena = storage.view(fx.make_layout((size,), (1,)))
            else:
                arena = None

            def run(bm, bn, row, column):
                _matmul_tile(
                    a,
                    b,
                    scales,
                    c,
                    partials_global,
                    counters,
                    shared,
                    arena,
                    row,
                    column,
                    BLOCK_M=bm,
                    BLOCK_N=bn,
                    STAGE_K=STAGE_K,
                    ROTATED=ROTATED,
                    LEFT_CACHE_MODIFIER=LEFT_CACHE_MODIFIER,
                    RIGHT_CACHE_MODIFIER=RIGHT_CACHE_MODIFIER,
                    TAIL_WIDTH=TAIL_WIDTH,
                    K_UNROLL=K_UNROLL,
                    ACCUMULATION_K=ACCUMULATION_K,
                    WAVES_M=WAVES_M,
                    WAVES_N=WAVES_N,
                    WAVE_GROUPS_N=WAVE_GROUPS_N,
                    OPERAND_PATH=OPERAND_PATH,
                    PREFETCH=PREFETCH,
                    GRID_SPLIT=GRID_SPLIT,
                    SPLIT_K=SPLIT_K,
                    LDS_BUFFER_STAGES=LDS_BUFFER_STAGES,
                    LDS_MODE=LDS_MODE,
                    OVERLAP=OVERLAP,
                    DECODE_ORDER=DECODE_ORDER,
                    STAGGER_K=STAGGER_K,
                )

            if fx.const_expr(EDGE_START):
                # Full-width blocks precede the subdivided region in x.
                # The latter enumerates all row pieces of one column first.
                full = EDGE_START // BLOCK_N
                groups = BLOCK_M // EDGE_M
                if fx.block_idx.x < full:
                    run(BLOCK_M, BLOCK_N, fx.block_idx.y, fx.block_idx.x)
                else:
                    offset = fx.block_idx.x - full
                    run(
                        EDGE_M,
                        EDGE_N,
                        fx.block_idx.y * groups + offset % groups,
                        EDGE_START // EDGE_N + offset // groups,
                    )
            else:
                row = fx.block_idx.y * GROUP_M + fx.block_idx.x % GROUP_M
                run(BLOCK_M, BLOCK_N, row, fx.block_idx.x // GROUP_M)

        _matmul_fp8(a, b, scales, c, partials_global, counters).launch(
            grid=grid, block=block, stream=stream
        )


def _compile_tile(a, b, scales, c, stream, config, *, rotated, workspace):
    a_view = flyc.from_torch_tensor(a, use_32bit_stride=True)
    b_view = flyc.from_torch_tensor(b, use_32bit_stride=True)
    scale_view = flyc.from_torch_tensor(scales, use_32bit_stride=True)
    c_view = flyc.from_torch_tensor(c, use_32bit_stride=True)
    a_view.mark_shape_dynamic(0)
    c_view.mark_shape_dynamic(0)
    if config.grid_split:
        partials, counters = (
            flyc.from_torch_tensor(t, use_32bit_stride=True) for t in workspace
        )
    else:
        partials, counters = workspace
    return flyc.compile(
        _launch_matmul_fp8,
        a_view,
        b_view,
        scale_view,
        c_view,
        partials,
        counters,
        stream,
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        STAGE_K=config.stage_k,
        ROTATED=rotated,
        LEFT_CACHE_MODIFIER=config.left_cache_modifier,
        RIGHT_CACHE_MODIFIER=config.right_cache_modifier,
        TAIL_WIDTH=config.tail_width,
        K_UNROLL=config.k_unroll,
        ACCUMULATION_K=config.accumulation_k,
        PREFETCH=config.prefetch,
        GRID_SPLIT=config.grid_split,
        WAVES_M=config.waves_m,
        WAVES_N=config.waves_n,
        WAVE_GROUPS_N=config.wave_groups_n,
        OPERAND_PATH=config.operand_path,
        SPLIT_K=config.split_k,
        GROUP_M=config.group_m,
        LDS_BUFFER_STAGES=config.lds_buffer_stages,
        LDS_MODE=config.lds_mode,
        OVERLAP=config.overlap,
        DECODE_ORDER=config.decode_order,
        STAGGER_K=config.stagger_k,
        EDGE_START=config.edge_start,
        EDGE_M=config.edge_m,
        EDGE_N=config.edge_n,
        DOT=config.dot,
    )


_compiled = {}


def _check(name, tensor, dtype, device):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if tensor.device != device or not tensor.is_cuda:
        raise ValueError(f"{name} must be on the same ROCm device as a")
    if tensor.layout != torch.strided or not tensor.is_contiguous() or tensor.is_neg():
        raise ValueError(f"{name} must be contiguous with no pending negation")
    if tensor.requires_grad and torch.is_grad_enabled():
        raise RuntimeError("matmul_fp8 is inference only")
    if tensor.numel() * tensor.element_size() >= 2**31:
        raise ValueError(f"{name} must fit in a signed 32-bit byte offset")


@dataclass(frozen=True)
class Layout:
    """Panel shape and the granularity for rounding up the physical extents."""

    rows: int
    width: int
    align_n: int
    align_k: int

    def shape(self, n, k):
        return (
            (n + self.align_n - 1) // self.align_n * self.align_n,
            (k + self.align_k - 1) // self.align_k * self.align_k,
        )


LAYOUTS = {
    "rows": Layout(1, 0, 16, 16),
    "small": Layout(16, 16, 16, 16),
    "pitch": Layout(1, 0, 16, 128),
    "aligned": Layout(1, 0, 128, 128),
    "panel": Layout(128, 64, 128, 64),
    "wide": Layout(128, 64, 128, 128),
    "strip": Layout(16, 128, 16, 128),
}


# Keep the experimental panel sweep separate from the seven calibrated defaults.
PANEL_LAYOUTS = {
    f"{r}x{w}": Layout(r, w, r, w) for r in (32, 64) for w in (32, 64, 128, 256, 512)
}
# Short N panels fit a small number of waves while preserving N16 alignment.
SHORT_PANELS = {
    f"{r}x{w}": Layout(r, w, 16, w)
    for r in (4, 8, 16)
    for w in (64, 128, 256, 512)
    if (r, w) != (16, 128)
}
NESTED = {
    f"nested-{r}x{w}": Layout(r, w, 128, 512)
    for r, w in ((8, 64), (8, 128), (16, 64), (16, 128), (32, 64), (32, 128))
}
ROTATED_LAYOUT = "rotated-8x512"
ALL_LAYOUTS = {
    **LAYOUTS,
    **PANEL_LAYOUTS,
    **{f"{r}x32": Layout(r, 32, r, 32) for r in (128, 256)},
    **SHORT_PANELS,
    **NESTED,
    ROTATED_LAYOUT: SHORT_PANELS["8x512"],
}


@dataclass(frozen=True, eq=False)
class Prepared:
    data: torch.Tensor
    n: int
    k: int
    layout: str

    @property
    def padded(self):
        return ALL_LAYOUTS[self.layout].shape(self.n, self.k)

    def schedule(self, m):
        return _select_tile(m, *self.padded)


def prepare(b, layout="rows"):
    """Prepare a persistent buffer. An aligned row layout may alias B."""
    if b.dtype not in (torch.float8_e4m3fn, torch.uint8) or b.ndim != 2:
        raise ValueError("expected E4M3FN weights or their bytes")
    _check("b", b, b.dtype, b.device)
    n, k = b.shape
    if layout not in ALL_LAYOUTS:
        raise ValueError(f"unknown weight layout {layout!r}")
    spec = ALL_LAYOUTS[layout]
    pn, pk = spec.shape(n, k)
    if min(n, k) < 1 or pn * pk >= 2**31:
        raise ValueError("require nonempty weights and <2 GiB physical storage")
    codes = b.view(torch.uint8)
    if ((codes & 127) == 127).any().item():
        raise ValueError("the FP16 bridge requires finite FP8 weights")
    if layout == ROTATED_LAYOUT:
        # s eeee abc -> s c eeee ab. Preserve sign, zero and every subnormal.
        codes = (codes & 128) | ((codes & 126) >> 1) | ((codes & 1) << 6)
    r, w = spec.rows, spec.width or pk
    if layout in NESTED:
        padded = torch.zeros((pn, pk), device=b.device, dtype=torch.uint8)
        padded[:n, :k].copy_(codes)
        data = (
            padded.view(pn // 128, 128 // r, r, pk // 512, 512 // w, w)
            .permute(0, 3, 1, 4, 2, 5)
            .contiguous()
        )
    elif r == 1:
        if (pn, pk) == (n, k) and b.data_ptr() % 16 == 0:
            data = codes.view(n, 1, 1, k)
        else:
            data = torch.zeros((pn, 1, 1, pk), dtype=torch.uint8, device=b.device)
            data[:n, 0, 0, :k].copy_(codes)
    else:
        data = torch.empty((pn // r, pk // w, r, w), dtype=torch.uint8, device=b.device)
        if (n, k) == (pn, pk):
            data.copy_(codes.view(pn // r, r, pk // w, w).transpose(1, 2))
        else:
            padded = torch.zeros((pn, pk), device=b.device, dtype=torch.uint8)
            padded[:n, :k].copy_(codes)
            data.copy_(padded.view(pn // r, r, pk // w, w).transpose(1, 2))
    return Prepared(data, n, k, layout)


def _check_schedule(config, layout, m, k, pn, pk):
    """Check the launch before either offline compilation or execution."""
    if not config.dot and config.block_m % (16 * config.waves_m):
        raise ValueError("each wave must own complete WMMA rows")
    if math.ceil(m / config.block_m) % config.group_m:
        raise ValueError("traversal groups must cover complete block rows")
    panel = ALL_LAYOUTS[layout]
    bounded = panel.width == 32 and panel.rows in (64, 128, 256)
    if config.edge_start and (
        not bounded
        or config.edge_start >= pn
        or (pn - config.edge_start) % config.edge_n
        or config.decode_order == "k8"
    ):
        raise ValueError("column subdivision must cover complete K16 panels")
    cross = (
        bounded
        and config.operand_path in ("shared", "a_registers")
        and not config.dot
        and not config.grid_split
        and config.wave_groups_n == 1
        and _irregular_width(config.block_n, pn)
        and config.stage_k % 32 == 0
        and config.decode_order != "k8"
    )
    if (pn % config.block_n and not cross) or pk % (config.stage_k * config.split_k):
        raise ValueError("the launch must tile the padded weight extent")
    if bounded and not cross:
        width = config.block_n // config.wave_groups_n
        if width % panel.rows and panel.rows % width:
            raise ValueError("this width needs bounded K16 panel loads")
    if config.accumulation_k and pk % (config.accumulation_k * config.split_k):
        raise ValueError("partial sums must partition K evenly")
    if config.operand_path in ("registers", "a_registers", "a_step") and k != pk:
        raise ValueError("direct register loads require a complete K axis")


def matmul_fp8(a, weights, scales, *, out=None):
    """Single kernel, even when N or K ends inside a vector."""
    if not isinstance(a, torch.Tensor):
        raise TypeError("a must be a BF16 tensor")
    _check("a", a, torch.bfloat16, a.device)
    if not isinstance(weights, Prepared):
        raise TypeError("use prepare() or prepare_adaptive() for the weight matrix")
    b = weights.data
    _check("b", b, torch.uint8, a.device)
    _check("scales", scales, torch.float32, a.device)
    n, k = weights.n, weights.k
    spec = ALL_LAYOUTS[weights.layout]
    pn, pk = weights.padded
    r, w = spec.rows, spec.width or pk
    expected = (
        (pn // 128, pk // 512, 128 // r, 512 // w, r, w)
        if weights.layout in NESTED
        else (pn // r, pk // w, r, w)
    )
    if min(n, k) < 1 or b.shape != expected:
        raise ValueError("packed storage does not match its logical shape and layout")
    if a.ndim != 2 or a.shape[1] != k or a.shape[0] <= 0:
        raise ValueError("expected A[M,K] matching logical K with positive M")
    m = a.shape[0]
    if scales.shape not in ((), (1,), (n,), (n, 1)):
        raise ValueError("scales must be scalar, [1], [N] or [N,1]")
    if m * n * 2 >= 2**31 or m > 65535 * 16:
        raise ValueError("output exceeds the buffer or grid limit")
    arch = getattr(torch.cuda.get_device_properties(a.device), "gcnArchName", "").split(
        ":"
    )[0]
    if not arch.startswith("gfx11"):
        raise ValueError("requires gfx11 wave32 BF16 WMMA")
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    else:
        _check("out", out, a.dtype, a.device)
        if out.shape != (m, n):
            raise ValueError("out must have shape [M,N]")
        for operand in (a, b, scales):
            lo = operand.data_ptr()
            if (
                lo < out.data_ptr() + out.nbytes
                and out.data_ptr() < lo + operand.nbytes
            ):
                raise ValueError("out must not overlap an input")
    if a.data_ptr() % 16 or b.data_ptr() % 16:
        raise ValueError("A and B require 16-byte aligned vector loads")

    # Singleton rows can have arbitrary strides. Canonicalize with metadata only.
    a = a.as_strided((m, k), (k, 1))
    scales = scales.view(-1).as_strided((scales.numel(),), (1,))
    c = out.as_strided((m, n), (n, 1))
    config = weights.schedule(m)
    _check_schedule(config, weights.layout, m, k, pn, pk)
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    rotated = weights.layout == ROTATED_LAYOUT
    # The benchmark binds independent scratch to each graph before capture.
    # A grid split specializes the two flat workspace extents to the M tile count.
    workspace = (
        weights.workspace.buffers(config, m, pn, a.device)
        if config.grid_split
        else (fx.Empty(), fx.Empty())
    )
    key = (
        a.device,
        n,
        k,
        b.shape,
        scales.numel(),
        config,
        rotated,
        math.ceil(m / config.block_m) if config.grid_split else None,
    )
    with torch.cuda.device(a.device):
        fn = _compiled.get(key)
        if fn is None:
            # Compiling with live inputs also issues the first launch.
            _compiled[key] = _compile_tile(
                a, b, scales, c, stream, config, rotated=rotated, workspace=workspace
            )
        else:
            fn(a, b, scales, c, *workspace, stream)
    return out
