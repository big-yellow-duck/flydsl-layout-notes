"""Adaptive repack. Choose the FP8 panel from N and K once, then vary M."""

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

    def __post_init__(self):
        if self.dot:
            if self.lds_mode != "none" or self.lds_buffer_stages != 0:
                raise ValueError("Dot waves keep both operands in registers")
        elif self.lds_buffer_stages < 1:
            raise ValueError("WMMA requires at least one LDS stage")
        elif self.lds_mode not in ("baseline", "padding", "swizzle"):
            raise ValueError("WMMA requires baseline, padding or swizzle")
        elif self.lds_mode == "swizzle" and self.stage_k not in (64, 128):
            raise ValueError("Swizzling requires a K64 or K128 panel")

    @property
    def threads_per_split(self):
        return WAVE_SIZE * self.waves_m * self.waves_n

    @property
    def threads_per_block(self):
        return self.threads_per_split * self.split_k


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
    lds_buffer_stages=1, lds_mode="swizzle",
    overlap=True, stagger_k=64, dot=False,
)
_TALL2 = Config(
    name="tall", block_m=256, block_n=128, stage_k=64,
    waves_m=4, waves_n=2, split_k=1, group_m=2,
    lds_buffer_stages=1, lds_mode="swizzle",
    overlap=True, stagger_k=64, dot=False,
)
_TALL4 = Config(
    name="tall", block_m=256, block_n=128, stage_k=64,
    waves_m=4, waves_n=2, split_k=1, group_m=4,
    lds_buffer_stages=1, lds_mode="swizzle",
    overlap=True, stagger_k=64, dot=False,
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


def _expand(word):
    top = fx.Uint32(0x80808080)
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


def _weight_tiles(view, bn, bk):
    ng, kg, pn, pk = [fx.size(view.shape[i]).to_py_value() for i in range(4)]
    return _panels(view, ng * pn, kg * pk, bn, bk, pn, pk)


def _load_activations(
    atom, reader, tile, dest, tv, copy_tile, tid, panel, logical_k, padded_k, bm, bk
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
            # The same owner handles the final one to seven values.
            scalar = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
            narrow = fx.make_tiled_copy(scalar, tv, copy_tile).get_slice(tid)
            _copy_valid_columns(
                scalar,
                narrow.partition_S(tile),
                narrow.retile(dest),
                narrow.partition_S(coords),
                logical_k,
                1,
                (logical_k // 8) * 8,
            )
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
):
    # 1. One block spans all live rows and four output channels.
    k = fx.size(b.shape[1]).to_py_value() * fx.size(b.shape[3]).to_py_value()
    padded_n = fx.size(b.shape[0]).to_py_value() * fx.size(b.shape[2]).to_py_value()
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
    a_gmem_load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
    b_gmem_load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Uint8)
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
        )
        fx.copy(b_gmem_load, b_global_source, b_staging_fragment)

    for base in range(k // (2 * STAGE_K)):
        for step in fx.range_constexpr(2):
            load_stage(base * 2 + step)
            words = b_staging_fragment.load().bitcast(fx.Uint32)
            for idx in fx.range_constexpr(4):
                left, right = _expand(words[idx])
                for row in fx.range_constexpr(BLOCK_M):
                    a_row = fx.slice(a_staging_fragment, (None, row, 0))
                    pairs = a_row.load().bitcast(fx.Uint32)
                    c_accum[2 * row] = _dot2(pairs[2 * idx], left, c_accum[2 * row])
                    c_accum[2 * row + 1] = _dot2(
                        pairs[2 * idx + 1], right, c_accum[2 * row + 1]
                    )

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
    # Move the three low row bits onto the K8 vector index.
    shift = 4 if stage_k == 128 else 3
    return shift


def _create_staging_views(
    shared, BLOCK_M, BLOCK_N, STAGE_K, SPLIT_K, LDS_BUFFER_STAGES, LDS_MODE, split_id
):
    """A and decoded B share a K layout. Each split has its own buffer slots."""
    pitch = STAGE_K + 8 if LDS_MODE == "padding" else STAGE_K

    def panel(rows):
        slot_stride = rows * pitch
        split_stride = LDS_BUFFER_STAGES * slot_stride
        storage = shared.allocate(
            fx.Array[fx.BFloat16, SPLIT_K * split_stride, 16]
        ).peek()
        layout = fx.make_layout(
            (SPLIT_K, LDS_BUFFER_STAGES, rows, STAGE_K),
            (split_stride, slot_stride, pitch, 1),
        )
        all_slots = storage.view(layout)
        first = fx.slice(all_slots, (split_id, 0, None, None))
        if LDS_MODE == "swizzle":
            shift = _swizzle_shift(STAGE_K)
            swizzle = fx.static(fx.SwizzleType.get(3, 3, shift))
            swizzled = fx.make_composed_layout(swizzle, 0, first.layout)
            first = fx.make_view(fx.get_iter(first), swizzled)
        return first, slot_stride

    a_view, a_stride = panel(BLOCK_M)
    b_view, b_stride = panel(BLOCK_N)
    return a_view, b_view, a_stride, b_stride


def _lds_slot_view(first, slot, stride, slots):
    if slots == 1:
        return first
    return fx.make_view(fx.get_iter(first) + slot * stride, first.layout)


@flyc.kernel
def _matmul_fp8(
    a: fx.Tensor,
    b: fx.Tensor,
    scales: fx.Tensor,
    c: fx.Tensor,
    *,
    BLOCK_M: fx.Constexpr,
    BLOCK_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    LDS_BUFFER_STAGES: fx.Constexpr,
    LDS_MODE: fx.Constexpr,
    OVERLAP: fx.Constexpr,
    STAGGER_K: fx.Constexpr,
):
    THREADS_PER_SPLIT = WAVE_SIZE * WAVES_M * WAVES_N
    k = fx.size(b.shape[1]).to_py_value() * fx.size(b.shape[3]).to_py_value()
    padded_n = fx.size(b.shape[0]).to_py_value() * fx.size(b.shape[2]).to_py_value()
    logical_k = fx.size(a.shape[1]).to_py_value()
    n = fx.size(c.shape[1]).to_py_value()
    per_channel = fx.size(scales.shape).to_py_value() != 1

    # 1. Interpret persistent B panels as logical tiles. A and B share the K axis.
    a_global_view = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_global_view = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_global_view = fx.rocdl.make_buffer_tensor(c, max_size=False)
    a_block_tiles = fx.flat_divide(a_global_view, (BLOCK_M, STAGE_K))
    b_block_tiles = _weight_tiles(b_global_view, BLOCK_N, STAGE_K)
    c_block_tiles = fx.flat_divide(c_global_view, (BLOCK_M, BLOCK_N))

    # 2. Adjacent blocks reuse B across a complete group of row tiles.
    block_row = fx.block_idx.y * GROUP_M + fx.block_idx.x % GROUP_M
    block_col = fx.block_idx.x // GROUP_M
    c_block_view = fx.slice(c_block_tiles, (None, None, block_row, block_col))
    split_id = fx.thread_idx.x // THREADS_PER_SPLIT
    thread = fx.thread_idx.x % THREADS_PER_SPLIT
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def lds_barrier():
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    # 3. Give each K split private BF16 panels and define the copy atoms.
    shared = fx.SharedAllocator()
    a_lds_view, b_lds_view, a_slot_stride, b_slot_stride = _create_staging_views(
        shared,
        BLOCK_M,
        BLOCK_N,
        STAGE_K,
        SPLIT_K,
        LDS_BUFFER_STAGES,
        LDS_MODE,
        split_id,
    )
    a_gmem_load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
    b_gmem_load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Uint8)
    lds_store = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)

    # 4. A thread moves eight contiguous BF16 values on both sides of the copy.
    a_staging_thread_layout = fx.make_ordered_layout(
        (THREADS_PER_SPLIT // (STAGE_K // 8), STAGE_K // 8), (1, 0)
    )
    a_staging_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    a_staging_copy_tile, a_staging_copy_tv = fx.make_layout_tv(
        a_staging_thread_layout, a_staging_value_layout
    )
    a_global_copy_plan = fx.make_tiled_copy(
        a_gmem_load, a_staging_copy_tv, a_staging_copy_tile
    )
    a_global_thread_copy = a_global_copy_plan.get_slice(thread)
    a_staging_copy_plan = fx.make_tiled_copy(
        lds_store, a_staging_copy_tv, a_staging_copy_tile
    )
    a_thread_staging_copy = a_staging_copy_plan.get_slice(thread)
    a_lds_destination = a_thread_staging_copy.partition_D(a_lds_view)
    a_staging_fragment = fx.make_fragment_like(a_lds_destination)
    a_global_destination = a_global_thread_copy.retile(a_staging_fragment)

    # 5. B ownership spans K16 throughout. One FP8 load becomes two BF16 stores.
    # At N16 K16 only the low 16 lanes have distinct rows to publish.
    B_COPY_THREADS = min(THREADS_PER_SPLIT, BLOCK_N * STAGE_K // 16)
    b_thread = thread % B_COPY_THREADS
    b_staging_thread_layout = fx.make_ordered_layout(
        (B_COPY_THREADS // (STAGE_K // 16), STAGE_K // 16), (1, 0)
    )
    b_staging_value_layout = fx.make_ordered_layout((1, 16), (1, 0))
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
    b_block_model = fx.slice(b_block_tiles, (None, None, 0, 0))
    b_thread_model = b_global_thread_copy.partition_S(b_block_model)
    b_code_fragment = fx.make_fragment_like(b_thread_model)
    b_lds_destination = b_thread_staging_copy.partition_D(b_lds_view)
    b_staging_fragment = fx.make_fragment_like(b_lds_destination)
    B_VECTORS = fx.size(b_code_fragment.shape).to_py_value() // 16
    b_staging_halves = fx.flat_divide(b_staging_fragment, (8, 1, 1))

    # 6. WMMA owns the accumulator and determines both operand fragments.
    mma_atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, MMA_K, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(
        mma_atom, fx.make_layout((WAVES_M, WAVES_N, 1), (1, WAVES_M, 0))
    )
    thread_mma = mma.thr_slice(thread)
    c_accum = thread_mma.make_fragment_C(c_block_view)
    c_accum.fill(0)
    a_lds_k_tiles = fx.flat_divide(a_lds_view, (BLOCK_M, MMA_K))
    b_lds_k_tiles = fx.flat_divide(b_lds_view, (BLOCK_N, MMA_K))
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

    def load_stage(stage):
        # Stagger adjacent column tiles by 128 K positions. A single wrap suffices.
        if fx.const_expr(STAGGER_K > 0 and k >= 16 * STAGGER_K):
            first = (block_col % 16) * (STAGGER_K // STAGE_K)
            count = k // STAGE_K
            index = stage + first
            panel = (index < count).select(index, index - count)
        else:
            panel = stage * SPLIT_K + split_id
        a_block_view = fx.slice(a_block_tiles, (None, None, block_row, panel))
        b_block_view = fx.slice(b_block_tiles, (None, None, block_col, panel))
        b_global_source = b_global_thread_copy.partition_S(b_block_view)
        fx.copy(b_gmem_load, b_global_source, b_code_fragment)
        _load_activations(
            a_gmem_load,
            a_global_thread_copy,
            a_block_view,
            a_global_destination,
            a_staging_copy_tv,
            a_staging_copy_tile,
            thread,
            panel,
            logical_k,
            k,
            BLOCK_M,
            STAGE_K,
        )

    def decode_half(chunk):
        vector, half = divmod(chunk, 2)
        b_vector = fx.slice(b_code_fragment, (None, vector, 0))
        words = b_vector.load().bitcast(fx.Uint32)
        x0, x1 = _expand(words[2 * half])
        y0, y1 = _expand(words[2 * half + 1])
        result = Vector.from_elements([x0, x1, y0, y1], fx.Uint32).bitcast(fx.BFloat16)
        b_half = fx.slice(b_staging_halves, (None, 0, 0, half, vector, 0))
        b_half.store(result)

    def decode_all():
        for chunk in fx.range_constexpr(2 * B_VECTORS):
            decode_half(chunk)

    def publish_stage(slot):
        a_slot_destination = _lds_slot_view(
            a_lds_destination, slot, a_slot_stride, LDS_BUFFER_STAGES
        )
        b_slot_destination = _lds_slot_view(
            b_lds_destination, slot, b_slot_stride, LDS_BUFFER_STAGES
        )
        fx.copy(lds_store, a_staging_fragment, a_slot_destination)
        if fx.const_expr(B_COPY_THREADS < THREADS_PER_SPLIT):
            if thread < B_COPY_THREADS:
                fx.copy(lds_store, b_staging_fragment, b_slot_destination)
        else:
            fx.copy(lds_store, b_staging_fragment, b_slot_destination)
        lds_barrier()

    def compute_stage(slot, has_next):
        a_panel = _lds_slot_view(a_lds_k_tiles, slot, a_slot_stride, LDS_BUFFER_STAGES)
        b_panel = _lds_slot_view(b_lds_k_tiles, slot, b_slot_stride, LDS_BUFFER_STAGES)
        for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
            a_step = fx.slice(a_panel, (None, None, 0, inner_k))
            b_step = fx.slice(b_panel, (None, None, 0, inner_k))
            a_r_source = a_lds2reg_thread_copy.partition_S(a_step)
            fx.copy(lds_load, a_r_source, a_r_destination)
            b_r_source = b_lds2reg_thread_copy.partition_S(b_step)
            fx.copy(lds_load, b_r_source, b_r_destination)
            if fx.const_expr(has_next and OVERLAP):
                # Spread the next panel's conversion across the current K16 steps.
                first = inner_k * (2 * B_VECTORS) // (STAGE_K // MMA_K)
                stop = (inner_k + 1) * (2 * B_VECTORS) // (STAGE_K // MMA_K)
                for chunk in fx.range_constexpr(first, stop):
                    decode_half(chunk)
            fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)
            if fx.const_expr(SPLIT_K > 1 or (not has_next and OVERLAP)):
                fx.rocdl.sched_barrier(0)

    # 7. Prime LDS, overlap loads and conversion with WMMA, then drain.
    # A single slot needs a read barrier before it can be overwritten.
    load_stage(0)
    decode_all()
    publish_stage(0)
    last = k // (STAGE_K * SPLIT_K) - 1
    for stage in range(last):
        load_stage(stage + 1)
        if fx.const_expr(OVERLAP or SPLIT_K > 1):
            fx.rocdl.sched_barrier(0)
        compute_stage(stage % LDS_BUFFER_STAGES, True)
        if fx.const_expr(not OVERLAP):
            decode_all()
        if fx.const_expr(LDS_BUFFER_STAGES == 1):
            lds_barrier()
        publish_stage((stage + 1) % LDS_BUFFER_STAGES)
    compute_stage(last % LDS_BUFFER_STAGES, False)

    # 8. The C copy follows the MMA accumulator's channel and row ownership.
    def store_output():
        # The identity tensor gives the actual (row, channel) of each C slot.
        coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((BLOCK_M, BLOCK_N))
        )
        owned = thread_mma.partition_C(coordinates)
        owner = fx.get_scalar(owned[0][1])
        values = fx.size(c_accum.shape[0]).to_py_value()
        rows = fx.size(c_accum.shape[1]).to_py_value()
        columns = fx.size(c_accum.shape[2]).to_py_value()
        multipliers = _load_scales(
            scales, block_col, BLOCK_N, owner, BLOCK_N // columns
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
            BLOCK_N,
        )

    # 9. Only the first K part writes C after the in-block reduction.
    if fx.const_expr(SPLIT_K == 1):
        store_output()
    else:
        # Each thread publishes its FP32 fragment in a private [part, thread] row.
        count = fx.size(c_accum.shape).to_py_value()
        part_size = THREADS_PER_SPLIT * count
        scratch = shared.allocate(fx.Array[fx.Float32, SPLIT_K * part_size, 16]).peek()
        partials = scratch.view(
            fx.make_layout((SPLIT_K, THREADS_PER_SPLIT, count), (part_size, count, 1))
        )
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
        lds_barrier()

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
    stream: fx.Stream,
    *,
    BLOCK_M: fx.Constexpr,
    BLOCK_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    LDS_BUFFER_STAGES: fx.Constexpr,
    LDS_MODE: fx.Constexpr,
    OVERLAP: fx.Constexpr,
    STAGGER_K: fx.Constexpr,
    DOT: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.size(b.shape[0]).to_py_value() * fx.size(b.shape[2]).to_py_value()
    THREADS_PER_SPLIT = WAVE_SIZE * WAVES_M * WAVES_N
    THREADS_PER_BLOCK = THREADS_PER_SPLIT * SPLIT_K
    grid = (n // BLOCK_N * GROUP_M, fx.ceildiv(m, BLOCK_M * GROUP_M), 1)
    block = (THREADS_PER_BLOCK, 1, 1)
    if fx.const_expr(DOT):
        _dot_impl(
            a, b, scales, c, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, STAGE_K=STAGE_K
        ).launch(grid=grid, block=block, stream=stream)
    else:
        _matmul_fp8(
            a,
            b,
            scales,
            c,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            STAGE_K=STAGE_K,
            WAVES_M=WAVES_M,
            WAVES_N=WAVES_N,
            SPLIT_K=SPLIT_K,
            GROUP_M=GROUP_M,
            LDS_BUFFER_STAGES=LDS_BUFFER_STAGES,
            LDS_MODE=LDS_MODE,
            OVERLAP=OVERLAP,
            STAGGER_K=STAGGER_K,
        ).launch(grid=grid, block=block, stream=stream)


def _compile_tile(a, b, scales, c, stream, config):
    a_view = flyc.from_torch_tensor(a, use_32bit_stride=True)
    b_view = flyc.from_torch_tensor(b, use_32bit_stride=True)
    scale_view = flyc.from_torch_tensor(scales, use_32bit_stride=True)
    c_view = flyc.from_torch_tensor(c, use_32bit_stride=True)
    a_view.mark_shape_dynamic(0)
    c_view.mark_shape_dynamic(0)
    return flyc.compile(
        _launch_matmul_fp8,
        a_view,
        b_view,
        scale_view,
        c_view,
        stream,
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        STAGE_K=config.stage_k,
        WAVES_M=config.waves_m,
        WAVES_N=config.waves_n,
        SPLIT_K=config.split_k,
        GROUP_M=config.group_m,
        LDS_BUFFER_STAGES=config.lds_buffer_stages,
        LDS_MODE=config.lds_mode,
        OVERLAP=config.overlap,
        STAGGER_K=config.stagger_k,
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


def _padded_shape(n, k):
    """Prefer K128 then N128 within 5% of the mandatory N16/K16 rounding."""
    if n < 1 or k < 1:
        raise ValueError("require positive N and K")
    pn, pk = math.ceil(n / 16) * 16, math.ceil(k / 16) * 16
    limit = min(pn * pk * 105 // 100, 2**31 - 1)
    if pn * pk > limit:
        raise ValueError("weight buffer must be smaller than 2 GiB")
    aligned_k = math.ceil(k / 128) * 128
    if pn * aligned_k <= limit:
        pk = aligned_k
    aligned_n = math.ceil(n / 128) * 128
    if aligned_n * pk <= limit:
        pn = aligned_n
    return pn, pk


def select_panel(n, k):
    """Return panel rows and bytes per row from the logical shape alone."""
    pn, pk = _padded_shape(n, k)
    if pk % 1024 == 0:
        # Two K512 substeps in each dot iteration.
        # TODO 1. Use 32 rows when N ≤ K and the physical N is divisible by 32, else 8.
        rows = None
        if rows is None:
            raise NotImplementedError("Fill in rows.")
        return rows, 512
    if pk % 64 == 0:
        return (32 if pn % 32 == 0 else 16), 64
    return 16, 16


@dataclass(frozen=True, eq=False)
class Prepared:
    data: torch.Tensor
    n: int
    k: int

    @property
    def padded(self):
        ng, kg, rows, width = self.data.shape
        return ng * rows, kg * width

    @property
    def layout(self):
        return f"{self.data.shape[2]}x{self.data.shape[3]}"

    def schedule(self, m):
        return _select_tile(m, *self.padded)


def prepare_once(b):
    """Prepare one persistent panel buffer per matrix, outside forward capture."""
    if (
        not isinstance(b, torch.Tensor)
        or b.dtype not in (torch.float8_e4m3fn, torch.uint8)
        or b.ndim != 2
    ):
        raise ValueError("expected E4M3FN weights or their bytes")
    _check("b", b, b.dtype, b.device)
    n, k = b.shape
    pn, pk = _padded_shape(n, k)
    rows, width = select_panel(n, k)
    codes = b.view(torch.uint8)
    if ((codes & 127) == 127).any().item():
        raise ValueError("the FP16 bridge requires finite FP8 weights")
    if (n, k) != (pn, pk):
        padded = torch.zeros((pn, pk), device=b.device, dtype=torch.uint8)
        padded[:n, :k].copy_(codes)
        codes = padded
    # Split both axes, then group the panel indices ahead of the local axes.
    split = codes.view(pn // rows, rows, pk // width, width)  # noqa: F841 - used in TODO 2
    # TODO 2. Group both panel indices before the local N and K coordinates.
    panels = None
    if panels is None:
        raise NotImplementedError("Fill in panels.")
    data = torch.empty(panels.shape, dtype=torch.uint8, device=b.device)
    data.copy_(panels)
    return Prepared(data, n, k)


def matmul_fp8(a, weights, scales, *, out=None):
    """Single kernel, even when N or K ends inside a vector."""
    if not isinstance(a, torch.Tensor):
        raise TypeError("a must be a BF16 tensor")
    _check("a", a, torch.bfloat16, a.device)
    if not isinstance(weights, Prepared):
        raise TypeError("use prepare_once() for the weight matrix")
    b = weights.data
    _check("b", b, torch.uint8, a.device)
    _check("scales", scales, torch.float32, a.device)
    n, k = weights.n, weights.k
    if (
        b.ndim != 4
        or weights.padded != _padded_shape(n, k)
        or b.shape[2] not in (8, 16, 32)
        or b.shape[3] not in (16, 64, 512)
    ):
        raise ValueError("packed storage does not match the logical shape")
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
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    key = (a.device, n, k, b.shape, scales.numel(), config)
    with torch.cuda.device(a.device):
        fn = _compiled.get(key)
        if fn is None:
            # Compiling with live inputs also issues the first launch.
            _compiled[key] = _compile_tile(a, b, scales, c, stream, config)
        else:
            fn(a, b, scales, c, stream)
    return out


def solve():
    assert select_panel(5120, 6144) == (32, 512)
    assert select_panel(14336, 5120) == (8, 512)
    assert select_panel(5120, 4864) == (32, 64)
    assert select_panel(17, 19) == (16, 16)
    # Include both tails. K=1019 rounds to 1024 and enables dot.
    for n, k in ((129, 1019), (1024, 1024), (1152, 1024), (65, 768), (17, 19)):
        raw = torch.arange(n * k).byte().view(n, k)
        raw[(raw & 127) == 127] = 0
        b = raw.cuda()
        w = prepare_once(b)
        address = w.data.data_ptr()
        pn, pk = w.padded
        restored = w.data.transpose(1, 2).reshape(pn, pk)
        assert torch.equal(restored[:n, :k], b)
        assert not restored[n:, :].count_nonzero().item()
        assert not restored[:n, k:].count_nonzero().item()
        s = 2.0 ** (torch.arange(n, device="cuda").float() % 5 - 3)
        # Select individual weights with one-hot activations. Include the last K.
        for m in (1, 8, 17, 64, 256):
            x = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
            idx = (k - 1 - 17 * torch.arange(m, device="cuda")) % k
            x[torch.arange(m, device="cuda"), idx] = 1
            ref = (b.view(torch.float8_e4m3fn).float()[:, idx].T * s).bfloat16()
            buf = torch.full((m * n + 32,), -99.0, dtype=x.dtype, device=x.device)
            out = buf[16:-16].view(m, n)
            assert matmul_fp8(x, w, s, out=out) is out
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            assert (buf[:16] == -99).all().item() and (buf[-16:] == -99).all().item()
            assert w.data.data_ptr() == address
    return "One weight buffer reused at five M sizes, including N and K tails"


if __name__ == "__main__":
    try:
        print("Exercise passed", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
