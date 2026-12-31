"""WMMA trial on gfx1151 with a grid split between 192 and 80 output columns.

Each workgroup selects a single body or remainder branch before entering
the K loop. The two paths share LDS storage and a tuned WMMA pipeline.
They take four independent views of the original B and output buffers.
No tail iteration carries a per-step predicate.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from rdna_linear.execute import projection_shape
from rdna_linear.projection import _shared_layout


@dataclass(frozen=True)
class Config:
    group_tile_m: int = 64
    group_tile_n: int = 64
    waves_m: int = 2
    waves_n: int = 2
    stage_k: int = 64
    stages: int = 2
    schedule: int = 5
    order: int = 1
    rotate: int = 0
    remainder: int = 80


@flyc.jit
def _panel(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    BK: fx.Constexpr,
    ST: fx.Constexpr,
    S: fx.Constexpr,
    ROT: fx.Constexpr,
    row,
    col,
    scratch,
):
    # The entire CTA takes the same branch, including its LDS barriers.
    tid = fx.thread_idx.x
    h = WM * WN * 256 // BK
    steps = 8192 // BK
    av = fx.rocdl.make_buffer_tensor(a, max_size=False)
    bv = fx.rocdl.make_buffer_tensor(b, max_size=False)
    cv = fx.rocdl.make_buffer_tensor(c, max_size=False)
    ga = fx.flat_divide(av, (BM, BK))
    gb = fx.flat_divide(bv, (BN, BK))
    out = fx.slice(fx.flat_divide(cv, (BM, BN)), (None, None, row, col))

    mem = scratch.peek()
    sa = mem.a.view(_shared_layout(BM, BK, BK, -1, ST))
    sb = mem.b.view(_shared_layout(BN, BK, BK, -1, ST))
    a0 = fx.slice(sa, (0, None, None))
    b0 = fx.slice(sb, (0, None, None))

    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    coord = fx.make_ordered_layout((h, BK // 8), (1, 0))
    vals = fx.make_ordered_layout((1, 8), (1, 0))
    tile, tv = fx.make_layout_tv(coord, vals)
    rd = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    sh = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    loader = fx.make_tiled_copy(rd, tv, tile).get_slice(tid)
    writer = fx.make_tiled_copy(sh, tv, tile).get_slice(tid)
    da = writer.partition_D(a0)
    db = writer.partition_D(b0)
    ar = fx.make_fragment_like(da)
    br = fx.make_fragment_like(db)
    dst_a = loader.retile(ar)
    dst_b = loader.retile(br)

    def prefetch(step):
        if fx.const_expr(ROT):
            kk = (step + fx.block_idx.x * ROT) % steps
        else:
            kk = step
        fx.copy(rd, loader.partition_S(fx.slice(gb, (None, None, col, kk))), dst_b)
        fx.copy(rd, loader.partition_S(fx.slice(ga, (None, None, row, kk))), dst_a)

    def publish(x, y):
        fx.copy(sh, br, y)
        fx.copy(sh, ar, x)
        sync()

    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((WM, WN, 1), (1, WM, 0)))
    thr = mma.thr_slice(tid)
    acc = thr.make_fragment_C(out)
    acc.fill(0)
    at = fx.flat_divide(a0, (BM, 16))
    bt = fx.flat_divide(b0, (BN, 16))
    af = thr.make_fragment_A(fx.slice(at, (None, None, 0, 0)))
    bf = thr.make_fragment_B(fx.slice(bt, (None, None, 0, 0)))
    an = thr.make_fragment_A(fx.slice(at, (None, None, 0, 0)))
    bn = thr.make_fragment_B(fx.slice(bt, (None, None, 0, 0)))
    ac = fx.make_tiled_copy_A(sh, mma).get_slice(tid)
    bc = fx.make_tiled_copy_B(sh, mma).get_slice(tid)
    ax = ac.retile(af)
    bx = bc.retile(bf)
    ay = ac.retile(an)
    by = bc.retile(bn)

    def compute(ta, tb, step, last=False):
        def fetch(z, x, y):
            fx.copy(sh, ac.partition_S(fx.slice(ta, (None, None, 0, z))), x)
            fx.copy(sh, bc.partition_S(fx.slice(tb, (None, None, 0, z))), y)

        if fx.const_expr(not last and S != 5):
            prefetch(step + 1)
        if fx.const_expr(S == 0):
            for p in fx.range_constexpr(BK // 16):
                fetch(p, ax, bx)
                fx.gemm(atom, acc, af, bf, acc)
        else:
            fetch(0, ax, bx)
            fx.rocdl.sched_barrier(0)
            if fx.const_expr(not last and S == 5):
                prefetch(step + 1)
            for p in fx.range_constexpr(BK // 32):
                fetch(2 * p + 1, ay, by)
                fx.gemm(atom, acc, af, bf, acc)
                fx.rocdl.sched_barrier(0)
                if fx.const_expr(p + 1 < BK // 32):
                    fetch(2 * p + 2, ax, bx)
                fx.gemm(atom, acc, an, bn, acc)
                if fx.const_expr(p + 1 < BK // 32):
                    fx.rocdl.sched_barrier(0)

    prefetch(0)
    publish(da, db)
    if fx.const_expr(ST == 1):
        for step in range(steps - 1):
            compute(at, bt, step)
            sync()
            publish(da, db)
        compute(at, bt, steps - 1, True)
    else:
        a1 = fx.slice(sa, (1, None, None))
        b1 = fx.slice(sb, (1, None, None))
        at1 = fx.flat_divide(a1, (BM, 16))
        bt1 = fx.flat_divide(b1, (BN, 16))
        da1 = writer.partition_D(a1)
        db1 = writer.partition_D(b1)
        for pair in range(steps // 2 - 1):
            compute(at, bt, pair * 2)
            publish(da1, db1)
            compute(at1, bt1, pair * 2 + 1)
            publish(da, db)
        compute(at, bt, steps - 2)
        publish(da1, db1)
        compute(at1, bt1, steps - 1, True)

    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(3), fx.BFloat16)
    cc = fx.make_tiled_copy_C(store, mma).get_slice(tid)
    vec = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
    for i in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
        vec[i] = acc[i].to(fx.BFloat16)
    fx.copy(store, cc.retile(vec), cc.partition_D(out))


@flyc.kernel
def _hc_down_asym(
    a: fx.Tensor,
    b0: fx.Tensor,
    b1: fx.Tensor,
    c0: fx.Tensor,
    c1: fx.Tensor,
    M: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    BK: fx.Constexpr,
    ST: fx.Constexpr,
    S: fx.Constexpr,
    O: fx.Constexpr,
    ROT: fx.Constexpr,
    T: fx.Constexpr,
):
    @fx.struct
    class Main:
        a: fx.Array[fx.BFloat16, ST * BM * BK, 16]
        b: fx.Array[fx.BFloat16, ST * BN * BK, 16]

    @fx.struct
    class Last:
        a: fx.Array[fx.BFloat16, ST * BM * BK, 16]
        b: fx.Array[fx.BFloat16, ST * T * BK, 16]

    @fx.union
    class Work:
        main: Main
        last: Last

    space = fx.SharedAllocator().allocate(Work)
    rows = M // BM
    cols = (272 - T) // BN
    at = fx.block_idx.x
    if fx.const_expr(O == 2):
        row = at // (cols + 1)
        col = at % (cols + 1)
    elif fx.const_expr(O == 1):
        row = at % rows
        col = (at // rows + cols) % (cols + 1)
    else:
        row = at % rows
        col = at // rows
    if col == cols:
        _panel(a, b1, c1, BM, T, WM * WN, 1, BK, ST, S, ROT, row, 0, space.last)
    else:
        _panel(a, b0, c0, BM, BN, WM, WN, BK, ST, S, ROT, row, col, space.main)


@flyc.jit
def _launch(
    a: fx.Tensor,
    b0: fx.Tensor,
    b1: fx.Tensor,
    c0: fx.Tensor,
    c1: fx.Tensor,
    M: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    BK: fx.Constexpr,
    ST: fx.Constexpr,
    S: fx.Constexpr,
    O: fx.Constexpr,
    ROT: fx.Constexpr,
    T: fx.Constexpr,
    stream: fx.Stream,
):
    _hc_down_asym(a, b0, b1, c0, c1, M, BM, BN, WM, WN, BK, ST, S, O, ROT, T).launch(
        grid=(M // BM * ((272 - T) // BN + 1), 1, 1),
        block=(32 * WM * WN, 1, 1),
        stream=stream,
    )


def parameters(m, c):
    bm, bn, wm, wn, bk, st = (
        c.group_tile_m,
        c.group_tile_n,
        c.waves_m,
        c.waves_n,
        c.stage_k,
        c.stages,
    )
    t = c.remainder
    if not (
        m in (512, 1024)
        and bm in (32, 64, 128)
        and bn in (32, 48, 64, 80, 96, 112, 128)
        and t in (16, 32, 48, 80, 144)
        and not (272 - t) % bn
        and wm in (1, 2, 4, 8)
        and wn in (1, 2, 4)
        and bk in (32, 64, 128)
        and st in (1, 2)
        and c.schedule in (0, 1, 5)
        and c.order in (0, 1, 2)
        and c.rotate in range(8)
    ):
        raise ValueError("Unsupported asymmetric projection")
    h = wm * wn * 256 // bk
    if (
        not h
        or any(v % h for v in (bm, bn, t))
        or bm % (16 * wm * wn)
        or bn % (16 * wn)
        or st * bk * (bm + max(bn, t)) > 32768
    ):
        raise ValueError("Unsupported asymmetric staging")
    return (m, bm, bn, wm, wn, bk, st, c.schedule, c.order, c.rotate, t)


def views(tensors, params):
    a, b, c = tensors
    n = 272 - params[-1]
    return a, b[:n], b[n:], c[:, :n], c[:, n:]


def compile_kernel(tensors, params, stream):
    args = [
        flyc.from_torch_tensor(t, use_32bit_stride=True) for t in views(tensors, params)
    ]
    return flyc.compile(_launch, *args, *params, stream, compile_only=True)


_PLANS = {}


def matmul(a, b, cfg):
    m, n, k = projection_shape(a, b)
    if (n, k, b.stride(0)) != (272, 8192, 8256) or any(
        t.requires_grad and torch.is_grad_enabled() for t in (a, b)
    ):
        raise ValueError("Expected a padded BF16 HC-down weight")
    key = a.device, m, cfg
    with torch.cuda.device(a.device):
        y = a.new_empty((m, 272))
        stream = fx.Stream(torch.cuda.current_stream())
        if key not in _PLANS:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm HC-down kernels before graph capture")
            params = parameters(m, cfg)
            _PLANS[key] = compile_kernel((a, b, y), params, stream), params
        op, params = _PLANS[key]
        op(*views((a, b, y), params), *params, stream)
    return y
