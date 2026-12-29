"""Wave-local BF16 dot products over native transposed weights."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm


@dataclass(frozen=True)
class Config:
    group_tile_m: int = 1
    group_tile_n: int = 1
    stage_k: int = 256
    right_cache_modifier: int = 1
    lanes: int = 32


def _dot2(x, y, acc):
    pair = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair, fx.Uint32(x).ir_value())
    right = llvm.bitcast(pair, fx.Uint32(y).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


@flyc.kernel
def _matmul_bf16(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    LANES: fx.Constexpr,
    UNROLL: fx.Constexpr,
    COLS: fx.Constexpr,
    CACHE: fx.Constexpr,
    CHAINS: fx.Constexpr,
):
    K = fx.get_scalar(b.shape[1])
    a_global_view = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_global_view = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_global_view = fx.rocdl.make_buffer_tensor(c, max_size=False)
    a_global_lane_tiles = fx.flat_divide(a_global_view, (1, 8))
    b_global_lane_tiles = fx.flat_divide(b_global_view, (1, 8))
    c_global_lane_tiles = fx.flat_divide(c_global_view, (1, 1))
    width = 32 // LANES
    first_col = fx.block_idx.x * (width * COLS) + fx.thread_idx.x // LANES
    lane = fx.thread_idx.x % LANES
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(3), fx.BFloat16)
    a_register_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
    b_register_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
    a_register_pairs = fx.make_rmem_tensor(M * 4, fx.Uint32)
    c_accum = fx.make_rmem_tensor(M * COLS * CHAINS, fx.Float32)
    c_accum.fill(0)
    for step in range(K // (8 * LANES * UNROLL)):
        for u in fx.range_constexpr(UNROLL):
            # TODO 1. Fill in chunk. See the lesson README.
            chunk = None
            if chunk is None:
                raise NotImplementedError("Fill in chunk.")
            for i in fx.range_constexpr(M):
                a_global_lane_view = fx.slice(a_global_lane_tiles, (0, None, i, chunk))
                fx.copy(load_a, a_global_lane_view, a_register_fragment)
                pairs = a_register_fragment.load().bitcast(fx.Uint32)
                for p in fx.range_constexpr(4):
                    a_register_pairs[i * 4 + p] = pairs[p]
            for j in fx.range_constexpr(COLS):
                col = first_col + j * width
                b_global_lane_view = fx.slice(
                    b_global_lane_tiles, (0, None, col, chunk)
                )
                fx.copy(load_b, b_global_lane_view, b_register_fragment)
                b_pairs = b_register_fragment.load().bitcast(fx.Uint32)
                for i in fx.range_constexpr(M):
                    for p in fx.range_constexpr(4):
                        # TODO 2. Fill in pos. See the lesson README.
                        pos = None
                        if pos is None:
                            raise NotImplementedError("Fill in pos.")
                        c_accum[pos] = _dot2(
                            a_register_pairs[i * 4 + p], b_pairs[p], c_accum[pos]
                        )
    c_register_fragment = fx.make_rmem_tensor(1, fx.BFloat16)
    for i in fx.range_constexpr(M):
        for j in fx.range_constexpr(COLS):
            pos = (i * COLS + j) * CHAINS
            total = c_accum[pos]
            for p in fx.range_constexpr(CHAINS - 1):
                total = total + c_accum[pos + p + 1]
            for l in fx.range_constexpr(LANES.bit_length() - 1):
                # TODO 3. Fill in partner. See the lesson README.
                partner = None
                if partner is None:
                    raise NotImplementedError("Fill in partner.")
                total = total + partner
            if lane == 0:
                c_register_fragment[0] = total.to(fx.BFloat16)
                c_global_lane_view = fx.slice(
                    c_global_lane_tiles, (None, 0, i, first_col + j * width)
                )
                fx.copy(store, c_register_fragment, c_global_lane_view)


@flyc.jit
def _launch_matmul_bf16(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    LANES: fx.Constexpr,
    UNROLL: fx.Constexpr,
    COLS: fx.Constexpr,
    CACHE: fx.Constexpr,
    CHAINS: fx.Constexpr,
    stream: fx.Stream,
):
    n = fx.get_scalar(b.shape[0])
    _matmul_bf16(a, b, c, M, LANES, UNROLL, COLS, CACHE, CHAINS).launch(
        grid=(n // (32 // LANES * COLS), 1, 1), block=(32, 1, 1), stream=stream
    )


def _fallback(m, n, k):
    return Config(group_tile_m=m)


_compiled = {}
RIGHT_LAYOUT = "column-major"

# fmt: off
# BEGIN GENERATED MATMUL CONFIGS
# Edit configs/*.csv, then run tools/sync_matmul_configs.py.
CONFIGS_BY_SHAPE = {
    (2, 64, 512): Config(group_tile_m=2),
}
CONFIGS_BY_ARCH = {
    'gfx1201': {
        (1, 75968, 2560): Config(group_tile_n=4),
        (1, 28672, 8192): Config(),
        (1, 8192, 28672): Config(),
        (1, 14336, 12288): Config(),
        (1, 12288, 14336): Config(),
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
    if config.right_cache_modifier not in range(7):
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

    lanes = cfg.lanes
    if m != cfg.group_tile_m or m > 4 or lanes not in (8, 16, 32):
        raise ValueError("Match M to one to four rows and use 8, 16 or 32 lanes")
    width = 32 // lanes
    if (
        cfg.group_tile_n <= 0
        or cfg.group_tile_n % width
        or n % cfg.group_tile_n
        or cfg.group_tile_n // width not in (1, 2, 4)
    ):
        raise ValueError("Each lane group needs one, two or four complete columns")
    if cfg.stage_k not in (8 * lanes, 16 * lanes, 32 * lanes) or k % cfg.stage_k:
        raise ValueError("Use one, two or four vectors per lane and complete K stages")
    cols = cfg.group_tile_n // width
    unroll = cfg.stage_k // (8 * lanes)
    chains = 1 if cols == 1 else 2
    constants = (m, lanes, unroll, cols, cfg.right_cache_modifier, chains)
    key = (a.device, constants)
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream(a.device))
        if key not in _compiled:
            views = [
                flyc.from_torch_tensor(t, use_32bit_stride=True)
                for t in (a, weight, out)
            ]
            views[0].mark_shape_dynamic(1, 8).mark_stride_dynamic(0, 8)
            views[1].mark_shape_dynamic(
                [0, 1], [cfg.group_tile_n, 8]
            ).mark_stride_dynamic(0, 8)
            views[2].mark_shape_dynamic(1, cfg.group_tile_n).mark_stride_dynamic(
                0, cfg.group_tile_n
            )
            _compiled[key] = flyc.compile(
                _launch_matmul_bf16, *views, *constants, stream
            )
        _compiled[key](a, weight, out, *constants, stream)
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
