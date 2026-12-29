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
def _matmul_bf16(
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
    a_global_view = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_global_view = fx.rocdl.make_buffer_tensor(b, max_size=False)  # noqa: F841 - used in TODO 1
    c_global_view = fx.rocdl.make_buffer_tensor(c, max_size=False)

    # B is already stored as (N, K). Both operands advance along contiguous K.
    a_global_block_tiles = fx.flat_divide(a_global_view, (BM, BK))
    # TODO 1. Fill in b_global_block_tiles. See the lesson README.
    b_global_block_tiles = None
    if b_global_block_tiles is None:
        raise NotImplementedError("Fill in b_global_block_tiles.")
    c_global_block_tiles = fx.flat_divide(c_global_view, (BM, BN))
    block = fx.block_idx.x
    lane = fx.thread_idx.x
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
    staging_thread_layout = fx.make_ordered_layout(
        (THREADS // (BK // 8), BK // 8), (1, 0)
    )
    staging_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    staging_copy_tile, staging_copy_tv = fx.make_layout_tv(
        staging_thread_layout, staging_value_layout
    )

    def staging_copy_plan(atom):
        return fx.make_tiled_copy(atom, staging_copy_tv, staging_copy_tile).get_slice(
            lane
        )

    write = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    read = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(A_CACHE), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(B_CACHE), fx.BFloat16)
    a_lds_destination = staging_copy_plan(write).partition_D(a_lds_block_view)
    b_lds_destination = staging_copy_plan(write).partition_D(b_lds_block_view)
    a_staging_fragment = fx.make_fragment_like(a_lds_destination)
    b_staging_fragment = fx.make_fragment_like(b_lds_destination)
    a_thread_staging_copy = staging_copy_plan(load_a)
    b_thread_staging_copy = staging_copy_plan(load_b)
    a_register_destination = a_thread_staging_copy.retile(a_staging_fragment)
    b_register_destination = b_thread_staging_copy.retile(b_staging_fragment)

    def prefetch(step):
        a_global_block_view = fx.slice(a_global_block_tiles, (None, None, 0, step))
        # TODO 2. Fill in b_global_block_view. See the lesson README.
        b_global_block_view = None
        if b_global_block_view is None:
            raise NotImplementedError("Fill in b_global_block_view.")
        fx.copy(
            load_b,
            b_thread_staging_copy.partition_S(b_global_block_view),
            b_register_destination,
        )
        fx.copy(
            load_a,
            a_thread_staging_copy.partition_S(a_global_block_view),
            a_register_destination,
        )

    def publish():
        fx.copy(write, a_staging_fragment, a_lds_destination)
        fx.copy(write, b_staging_fragment, b_lds_destination)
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
    a_lds2reg_thread_copy = fx.make_tiled_copy_A(read, mma).get_slice(lane)
    b_lds2reg_thread_copy = fx.make_tiled_copy_B(read, mma).get_slice(lane)
    a_mma_destination = a_lds2reg_thread_copy.retile(a_register_mma_fragment)
    b_mma_destination = b_lds2reg_thread_copy.retile(b_register_mma_fragment)
    c_accum = thread_mma.make_fragment_C(c_global_block_view)
    c_accum.fill(0)

    def compute():
        for step in fx.range_constexpr(BK // 16):
            a_lds_mma_view = fx.slice(a_lds_block_tiles, (None, None, 0, step))
            # TODO 3. Fill in b_lds_mma_view. See the lesson README.
            b_lds_mma_view = None
            if b_lds_mma_view is None:
                raise NotImplementedError("Fill in b_lds_mma_view.")
            fx.copy(
                read,
                a_lds2reg_thread_copy.partition_S(a_lds_mma_view),
                a_mma_destination,
            )
            fx.copy(
                read,
                b_lds2reg_thread_copy.partition_S(b_lds_mma_view),
                b_mma_destination,
            )
            fx.gemm(
                atom, c_accum, a_register_mma_fragment, b_register_mma_fragment, c_accum
            )

    prefetch(0)
    publish()
    for step in range(k // BK - 1):
        prefetch(step + 1)
        compute()
        sync()
        publish()
    compute()
    c_register_fragment = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
    for slot in fx.range_constexpr(fx.size(c_accum.shape).to_py_value()):
        c_register_fragment[slot] = c_accum[slot].to(fx.BFloat16)
    # Bounded buffer stores ignore rows past M. Every N tile is complete.
    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(3), fx.BFloat16)
    c_global_copy = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    fx.copy(
        store,
        c_global_copy.retile(c_register_fragment),
        c_global_copy.partition_D(c_global_block_view),
    )


@flyc.jit
def _launch_matmul_bf16(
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
    _matmul_bf16(a, b, c, m, n, k, BM, BN, BK, A_CACHE, B_CACHE, PAD).launch(
        grid=(n // BN, 1, 1), block=(32 * (BN // 16), 1, 1), stream=stream
    )


def _fallback(m, n, k):
    return Config(
        group_tile_m=16 if m <= 16 else 32,
        stage_k=512 if k % 512 == 0 and m <= 16 else 256,
    )


RIGHT_LAYOUT = "column-major"

# fmt: off
# BEGIN GENERATED MATMUL CONFIGS
# Edit configs/*.csv, then run tools/sync_matmul_configs.py.
CONFIGS_BY_SHAPE = {
    (2, 64, 512): Config(stage_k=256),
}
CONFIGS_BY_ARCH = {
    'gfx1201': {
        (5, 151936, 2048): Config(),
        (16, 151936, 2048): Config(),
        (32, 151936, 2048): Config(
            group_tile_m=32,
            stage_k=256,
            right_cache_modifier=5,
        ),
    },
}
# END GENERATED MATMUL CONFIGS
# fmt: on


def _choose(m, n, k, arch, config):
    if config is None:
        key = (m, n, k)
        config = (
            CONFIGS_BY_ARCH.get(arch, {}).get(key)
            or CONFIGS_BY_SHAPE.get(key)
            or _fallback(m, n, k)
        )
    if not isinstance(config, Config) or any(
        type(v) is not int for v in vars(config).values()
    ):
        raise TypeError("Expected a Config with integer fields")
    if config.right_cache_modifier not in range(
        7
    ) or config.left_cache_modifier not in range(7):
        raise ValueError("Invalid buffer cache modifier")
    return config


def matmul_bf16(a, b, *, out=None, config=None):
    """Compute a @ b, where b is the column-major view weight.T."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("Expected [M,K] and [K,N]")
    m, k = a.shape
    n = b.size(1)
    if min(m, n, k) <= 0 or max(m * n, m * k, n * k) >= 2**30:
        raise ValueError("Use positive BF16 shapes below 2 GiB per tensor")
    if not a.is_cuda or a.device != b.device or torch.version.hip is None:
        raise ValueError("Expected both tensors on one ROCm device")
    arch = torch.cuda.get_device_properties(a.device).gcnArchName.split(":")[0]
    if arch != "gfx1201":
        raise ValueError("This example targets gfx1201")
    weight = b.T
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    if out.shape != (m, n) or out.device != a.device:
        raise ValueError("Expected [M,N] on the input device")
    for t in (a, weight, out):
        if (
            t.dtype != torch.bfloat16
            or t.is_neg()
            or not t.is_contiguous()
            or t.data_ptr() % 16
        ):
            raise ValueError("Expected aligned contiguous BF16 A, weight and output")
        if t.requires_grad and torch.is_grad_enabled():
            raise ValueError("Inference only")
    if any(torch._C._overlaps(t, out) for t in (a, weight)):
        raise ValueError("Output must not overlap an input")
    cfg = _choose(m, n, k, arch, config)

    bm, bn, bk = cfg.group_tile_m, cfg.group_tile_n, cfg.stage_k
    if bm not in (16, 32) or m > bm or bn not in (16, 32, 64) or n % bn:
        raise ValueError("Fit M in one group and use complete N tiles")
    if bk not in (128, 256, 512) or k % bk or bn * 2 % (bk // 8):
        raise ValueError("K must contain whole stages with a legal cooperative copy")
    if cfg.pad not in (0, 8, 16, 24) or 2 * (bm + bn) * (bk + cfg.pad) > 65536:
        raise ValueError("Invalid LDS pitch or capacity")
    with torch.cuda.device(a.device):
        _launch_matmul_bf16(
            a,
            weight,
            out,
            m,
            n,
            k,
            bm,
            bn,
            bk,
            cfg.left_cache_modifier,
            cfg.right_cache_modifier,
            cfg.pad,
            fx.Stream(torch.cuda.current_stream(a.device)),
        )
    return out


def solve():
    """Check the full logical output and sentinels around the caller's buffer."""
    with torch.inference_mode():
        m, n, k = 2, 64, 512
        a = torch.zeros(m, k, dtype=torch.bfloat16, device="cuda")
        a[0, :8] = 1
        a[0, 24:26] = torch.tensor([2, 3], device="cuda")
        a[0, 280:282] = torch.tensor([-1, 4], device="cuda")
        a[1] = torch.arange(k, device="cuda") % 3 - 1
        w = torch.full((n, k), -1, device="cuda", dtype=a.dtype)
        w[:, ::2] = (torch.arange(n, device="cuda") % 8 + 1)[:, None]
        b = w.T
        ref = (a.float() @ b.float()).bfloat16()
        assert ref[0, 35].item() == 9
        guarded = torch.full((m + 2, n), -99, device="cuda", dtype=a.dtype)
        c = guarded[1:-1]
        assert matmul_bf16(a, b, out=c) is c
        torch.cuda.synchronize()
        torch.testing.assert_close(c, ref, rtol=0, atol=0)
        assert (guarded[[0, -1]] == -99).all()
        torch.manual_seed(587)
        x = torch.randn(1, 2048, device=a.device, dtype=a.dtype)
        weight = torch.randn(96, 2048, device=a.device, dtype=a.dtype)
        actual = matmul_bf16(x, weight.T)
        ref = x.float() @ weight.float().T
        assert (actual.float() - ref).norm() / ref.norm() < 0.003
        torch.cuda.synchronize()
        return "C[0, 35] = 9, all 128 outputs and guard rows checked"


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
