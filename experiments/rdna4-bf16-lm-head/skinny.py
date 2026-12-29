"""RDNA 4 BF16 skinny GEMM with contiguous [N, K] checkpoint weights."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu


@dataclass(frozen=True)
class Config:
    group_tile_m: int = 16
    group_tile_n: int = 32
    stage_k: int = 512
    right_cache_modifier: int = 1
    left_cache_modifier: int = 0
    pad: int = 8


@flyc.kernel
def _skinny(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    A_CACHE: fx.Constexpr,
    B_CACHE: fx.Constexpr,
    PAD: fx.Constexpr,
):
    # Each wave computes all M rows for a different set of 16 logits.
    WAVES = BN // 16
    THREADS = WAVES * 32
    PITCH = BK + PAD
    lane = fx.thread_idx.x
    block = fx.block_idx.x
    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_buffer = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_buffer = fx.rocdl.make_buffer_tensor(c, max_size=False)

    # B is already stored as (N, K). Both operands advance along contiguous K.
    a_global_view = fx.make_view(fx.get_iter(a_buffer), fx.make_layout((m, k), (k, 1)))
    b_global_view = fx.make_view(fx.get_iter(b_buffer), fx.make_layout((n, k), (k, 1)))
    c_global_view = fx.make_view(fx.get_iter(c_buffer), fx.make_layout((m, n), (n, 1)))
    a_global_block_tiles = fx.flat_divide(a_global_view, (BM, BK))
    b_global_block_tiles = fx.flat_divide(b_global_view, (BN, BK))
    c_global_block_tiles = fx.flat_divide(c_global_view, (BM, BN))
    c_global_block_view = fx.slice(c_global_block_tiles, (None, None, 0, block))

    @fx.struct
    class Shared:
        a: fx.Array[fx.BFloat16, BM * PITCH, 16]
        b: fx.Array[fx.BFloat16, BN * PITCH, 16]

    lds = fx.SharedAllocator().allocate(Shared).peek()
    a_lds_block_view = lds.a.view(fx.make_layout((BM, BK), (PITCH, 1)))
    b_lds_block_view = lds.b.view(fx.make_layout((BN, BK), (PITCH, 1)))
    lds_spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

    # Every thread fetches eight adjacent BF16 values per copy.
    thread_layout = fx.make_ordered_layout((THREADS // (BK // 8), BK // 8), (1, 0))
    value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    copy_tile, copy_tv = fx.make_layout_tv(thread_layout, value_layout)

    def copy_plan(atom):
        return fx.make_tiled_copy(atom, copy_tv, copy_tile).get_slice(lane)

    write = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    read = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(A_CACHE), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(B_CACHE), fx.BFloat16)
    a_lds_destination = copy_plan(write).partition_D(a_lds_block_view)
    b_lds_destination = copy_plan(write).partition_D(b_lds_block_view)
    a_register_fragment = fx.make_fragment_like(a_lds_destination)
    b_register_fragment = fx.make_fragment_like(b_lds_destination)
    a_global_copy = copy_plan(load_a)
    b_global_copy = copy_plan(load_b)
    a_register_destination = a_global_copy.retile(a_register_fragment)
    b_register_destination = b_global_copy.retile(b_register_fragment)

    def prefetch(step):
        a_global_block_view = fx.slice(a_global_block_tiles, (None, None, 0, step))
        b_global_block_view = fx.slice(b_global_block_tiles, (None, None, block, step))
        fx.copy(
            load_b,
            b_global_copy.partition_S(b_global_block_view),
            b_register_destination,
        )
        fx.copy(
            load_a,
            a_global_copy.partition_S(a_global_block_view),
            a_register_destination,
        )

    def publish():
        fx.copy(write, a_register_fragment, a_lds_destination)
        fx.copy(write, b_register_fragment, b_lds_destination)
        sync()

    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, WAVES, 1), (1, 1, 0)))
    thread_mma = mma.thr_slice(lane)
    a_lds_block_tiles = fx.flat_divide(a_lds_block_view, (BM, 16))
    b_lds_block_tiles = fx.flat_divide(b_lds_block_view, (BN, 16))
    a_register_mma_fragment = thread_mma.make_fragment_A(
        fx.slice(a_lds_block_tiles, (None, None, 0, 0))
    )
    b_register_mma_fragment = thread_mma.make_fragment_B(
        fx.slice(b_lds_block_tiles, (None, None, 0, 0))
    )
    a_lds_copy = fx.make_tiled_copy_A(read, mma).get_slice(lane)
    b_lds_copy = fx.make_tiled_copy_B(read, mma).get_slice(lane)
    a_mma_destination = a_lds_copy.retile(a_register_mma_fragment)
    b_mma_destination = b_lds_copy.retile(b_register_mma_fragment)
    acc = thread_mma.make_fragment_C(c_global_block_view)
    acc.fill(0)

    def compute():
        for step in fx.range_constexpr(BK // 16):
            a_lds_mma_view = fx.slice(a_lds_block_tiles, (None, None, 0, step))
            b_lds_mma_view = fx.slice(b_lds_block_tiles, (None, None, 0, step))
            fx.copy(read, a_lds_copy.partition_S(a_lds_mma_view), a_mma_destination)
            fx.copy(read, b_lds_copy.partition_S(b_lds_mma_view), b_mma_destination)
            fx.gemm(atom, acc, a_register_mma_fragment, b_register_mma_fragment, acc)

    prefetch(0)
    publish()
    for step in range(k // BK - 1):
        prefetch(step + 1)
        compute()
        sync()
        publish()
    compute()
    c_register_fragment = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
    for slot in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
        c_register_fragment[slot] = acc[slot].to(fx.BFloat16)
    # Bounded buffer stores ignore rows past M. Every N tile is complete.
    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(3), fx.BFloat16)
    c_global_copy = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    fx.copy(
        store,
        c_global_copy.retile(c_register_fragment),
        c_global_copy.partition_D(c_global_block_view),
    )


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    A_CACHE: fx.Constexpr,
    B_CACHE: fx.Constexpr,
    PAD: fx.Constexpr,
    stream: fx.Stream,
):
    _skinny(a, b, c, m, n, k, BM, BN, BK, A_CACHE, B_CACHE, PAD).launch(
        grid=(n // BN, 1, 1), block=(32 * (BN // 16), 1, 1), stream=stream
    )


def default_config(m: int) -> Config:
    if not 1 <= m <= 32:
        raise ValueError("Expected 1 to 32 projected rows")
    if m <= 16:
        return Config()
    return Config(group_tile_m=32, stage_k=256, right_cache_modifier=5)


def _validate(a, b, config):
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Expected [M, K] activations and [N, K] weights")
    if a.device != b.device or not a.is_cuda or torch.version.hip is None:
        raise ValueError("Both operands must be on the same ROCm device")
    if (
        torch.cuda.get_device_properties(a.device).gcnArchName.split(":")[0]
        != "gfx1201"
    ):
        raise ValueError("Only gfx1201 has been verified")
    for t in (a, b):
        if (
            t.dtype != torch.bfloat16
            or not t.is_contiguous()
            or t.data_ptr() % 16
            or t.is_neg()
        ):
            raise ValueError("Expected contiguous, 16-byte aligned BF16 inputs")
        if torch.is_grad_enabled() and t.requires_grad:
            raise ValueError("Inference only. Disable gradient tracking.")
        if t.numel() * t.element_size() >= 2**31:
            raise ValueError("Operand must fit signed 32-bit byte offsets")
    m, k = a.shape
    n = b.shape[0]
    if k != 2048 or n < 1:
        raise ValueError("Expected K=2048 and a nonempty vocabulary")
    cfg = default_config(m) if config is None else config
    if not isinstance(cfg, Config) or any(
        type(v) is not int for v in vars(cfg).values()
    ):
        raise TypeError("Expected a Config with integer fields")
    bm, bn, bk = cfg.group_tile_m, cfg.group_tile_n, cfg.stage_k
    if bm not in (16, 32) or not 1 <= m <= bm or bn not in (16, 32, 64) or n % bn:
        raise ValueError("M must fit a single tile and N must contain whole tiles")
    if bk not in (128, 256, 512) or (bn * 2) % (bk // 8):
        raise ValueError("A K row must fit whole cooperative copies")
    if cfg.pad not in (0, 8, 16, 24) or 2 * (bm + bn) * (bk + cfg.pad) > 65536:
        raise ValueError("Invalid LDS pitch or capacity")
    if any(
        c not in range(7) for c in (cfg.left_cache_modifier, cfg.right_cache_modifier)
    ):
        raise ValueError("Invalid gfx1201 load cache modifier")
    return cfg


def matmul_bf16(
    a: torch.Tensor, b: torch.Tensor, config: Config | None = None
) -> torch.Tensor:
    """Compute a @ b.T with FP32 accumulation and BF16 output, without repacking."""
    c = _validate(a, b, config)
    m, k = a.shape
    n = b.shape[0]
    with torch.cuda.device(a.device):
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
        _launch(
            a,
            b,
            out,
            m,
            n,
            k,
            c.group_tile_m,
            c.group_tile_n,
            c.stage_k,
            c.left_cache_modifier,
            c.right_cache_modifier,
            c.pad,
            fx.Stream(torch.cuda.current_stream()),
        )
    return out
