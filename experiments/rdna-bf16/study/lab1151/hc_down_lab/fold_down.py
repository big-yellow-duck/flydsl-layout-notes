"""Single-launch 272-column WMMA with one extra 16-column strip per CTA.

A group of 256//N workgroups covers (256//N)*R rows. Tail modes
0 and 1 give workgroup c the c-th strip of R rows for columns 256..271.
Mode 2 puts all strips in the first workgroup, sharing the entire tail
through LDS once. Every input row participates in one tail projection.
The extra WMMA can reuse the current A fragment or reread it from LDS.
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
    group_tile_n: int = 64
    wave_rows: int = 16
    waves_n: int = 1
    stage_k: int = 64
    separate: int = 0
    tail: int = 0
    transpose: int = 0
    cache: int = 0
    rotate: int = 0


@flyc.kernel
def _hc_down_fold(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    BN: fx.Constexpr,
    R: fx.Constexpr,
    WN: fx.Constexpr,
    BK: fx.Constexpr,
    S: fx.Constexpr,
    T: fx.Constexpr,
    B: fx.Constexpr,
    ROT: fx.Constexpr,
):
    WM = 256 // BN
    BM = WM * R
    CN = BN // WN
    NTHREAD = 32 * WM * WN
    K = 8192
    tid = fx.thread_idx.x
    wave = tid // 32
    lane = tid % 32
    if fx.const_expr(T):
        tile_m = fx.block_idx.x % (M // BM)
        tile_n = fx.block_idx.x // (M // BM)
    else:
        tile_m = fx.block_idx.x // WM
        tile_n = fx.block_idx.x % WM
    mpart = wave % WM
    npart = wave // WM
    row = tile_m * WM + mpart
    col = tile_n * WN + npart
    if fx.const_expr(S >= 4):
        own = col == 0
    else:
        own = wave == tile_n
    av = fx.rocdl.make_buffer_tensor(a, max_size=False)
    bv = fx.rocdl.make_buffer_tensor(b, max_size=False)
    cv = fx.rocdl.make_buffer_tensor(c, max_size=False)
    ga = fx.flat_divide(av, (BM, BK))
    gb = fx.flat_divide(bv, (BN, BK))
    gt = fx.flat_divide(bv, (16, 16))
    main = fx.slice(fx.flat_divide(cv, (R, CN)), (None, None, row, col))
    tail = fx.slice(fx.flat_divide(cv, (R, 16)), (None, None, row, 16))

    TSPACE = 16 * BK if S >= 2 else 8

    @fx.struct
    class Shared:
        a: fx.Array[fx.BFloat16, BM * BK, 16]
        b: fx.Array[fx.BFloat16, BN * BK, 16]
        extra: fx.Array[fx.BFloat16, TSPACE, 16]

    lds = fx.SharedAllocator().allocate(Shared).peek()
    a_s = fx.slice(lds.a.view(_shared_layout(BM, BK, BK, -1, 1)), (0, None, None))
    b_s = fx.slice(lds.b.view(_shared_layout(BN, BK, BK, -1, 1)), (0, None, None))
    ta = fx.flat_divide(a_s, (R, 16))
    tb = fx.flat_divide(b_s, (CN, 16))
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    threads = fx.make_ordered_layout((NTHREAD // (BK // 8), BK // 8), (1, 0))
    values = fx.make_ordered_layout((1, 8), (1, 0))
    tile, tv = fx.make_layout_tv(threads, values)
    rd = fx.make_copy_atom(fx.rocdl.BufferCopy128b(B), fx.BFloat16)
    lds128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    reader = fx.make_tiled_copy(rd, tv, tile).get_slice(tid)
    writer = fx.make_tiled_copy(lds128, tv, tile).get_slice(tid)
    da = writer.partition_D(a_s)
    db = writer.partition_D(b_s)
    ar = fx.make_fragment_like(da)
    br = fx.make_fragment_like(db)
    dst_a = reader.retile(ar)
    dst_b = reader.retile(br)
    if fx.const_expr(S >= 2):
        tg = fx.flat_divide(bv, (16, BK))
        t_s = fx.slice(
            lds.extra.view(_shared_layout(16, BK, BK, -1, 1)), (0, None, None)
        )
        ts = fx.flat_divide(t_s, (16, 16))
        dt = writer.partition_D(t_s)
        tr = fx.make_fragment_like(dt)
        dst_t = reader.retile(tr)

    def offset(step):
        if fx.const_expr(ROT):
            return (step + ROT * fx.block_idx.x) % (K // BK)
        else:
            return step

    def fetch_strip(step):
        fx.copy(rd, reader.partition_S(fx.slice(tg, (None, None, 16, step))), dst_t)

    def write_strip():
        fx.copy(lds128, tr, dt)

    def prefetch(step):
        kk = offset(step)
        fx.copy(rd, reader.partition_S(fx.slice(gb, (None, None, tile_n, kk))), dst_b)
        fx.copy(rd, reader.partition_S(fx.slice(ga, (None, None, tile_m, kk))), dst_a)

        if fx.const_expr(S >= 4):
            if tile_n == 0:
                fetch_strip(kk)
        elif fx.const_expr(S >= 2):
            fetch_strip(kk)

    def publish():
        fx.copy(lds128, br, db)
        fx.copy(lds128, ar, da)
        if fx.const_expr(S >= 4):
            if tile_n == 0:
                write_strip()
        elif fx.const_expr(S >= 2):
            write_strip()
        sync()

    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 0, 0)))
    thr = mma.thr_slice(lane)
    acc = thr.make_fragment_C(main)
    acc.fill(0)
    last = thr.make_fragment_C(tail)
    last.fill(0)
    af = thr.make_fragment_A(fx.slice(ta, (None, None, 0, 0)))
    bf = thr.make_fragment_B(fx.slice(tb, (None, None, 0, 0)))
    tf = thr.make_fragment_B(fx.slice(gt, (None, None, 16, 0)))
    ac = fx.make_tiled_copy_A(lds128, mma).get_slice(lane)
    bc = fx.make_tiled_copy_B(lds128, mma).get_slice(lane)
    tc = fx.make_tiled_copy_B(lds128 if S >= 2 else rd, mma).get_slice(lane)
    a_dst = ac.retile(af)
    b_dst = bc.retile(bf)
    t_dst = tc.retile(tf)

    def read_a(q):
        fx.copy(lds128, ac.partition_S(fx.slice(ta, (None, None, mpart, q))), a_dst)

    def read_tail(kk, q):
        if fx.const_expr(S >= 2):
            fx.copy(lds128, tc.partition_S(fx.slice(ts, (None, None, 0, q))), t_dst)
        else:
            fx.copy(rd, tc.partition_S(fx.slice(gt, (None, None, 16, kk + q))), t_dst)

    def compute(step):
        kk = offset(step) * (BK // 16)
        for q in fx.range_constexpr(BK // 16):
            read_a(q)
            fx.copy(lds128, bc.partition_S(fx.slice(tb, (None, None, npart, q))), b_dst)
            fx.gemm(atom, acc, af, bf, acc)
            if fx.const_expr(S % 2 == 0):  # noqa: SIM102 - specialize before testing wave ID
                if own:
                    read_tail(kk, q)
                    fx.gemm(atom, last, af, tf, last)
        if fx.const_expr(S % 2 == 1):  # noqa: SIM102 - wave ID is a runtime value
            if own:
                for q in fx.range_constexpr(BK // 16):
                    read_tail(kk, q)
                    read_a(q)
                    fx.gemm(atom, last, af, tf, last)

    prefetch(0)
    publish()
    for step in range(K // BK - 1):
        prefetch(step + 1)
        compute(step)
        sync()
        publish()
    compute(K // BK - 1)

    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(3), fx.BFloat16)
    cc = fx.make_tiled_copy_C(store, mma).get_slice(lane)

    def emit(source, view):
        vec = fx.make_rmem_tensor(source.layout, fx.BFloat16)
        for i in fx.range_constexpr(fx.size(source.shape).to_py_value()):
            vec[i] = source[i].to(fx.BFloat16)
        fx.copy(store, cc.retile(vec), cc.partition_D(view))

    emit(acc, main)
    if own:
        emit(last, tail)


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    BN: fx.Constexpr,
    R: fx.Constexpr,
    WN: fx.Constexpr,
    BK: fx.Constexpr,
    S: fx.Constexpr,
    T: fx.Constexpr,
    B: fx.Constexpr,
    ROT: fx.Constexpr,
    stream: fx.Stream,
):
    _hc_down_fold(a, b, c, M, BN, R, WN, BK, S, T, B, ROT).launch(
        grid=(M // R, 1, 1), block=(32 * (256 // BN) * WN, 1, 1), stream=stream
    )


def parameters(m, c):
    bn, r, wn, bk = c.group_tile_n, c.wave_rows, c.waves_n, c.stage_k
    if (
        m not in (512, 1024)
        or bn not in (32, 64, 128)
        or r not in (16, 32)
        or wn not in (1, 2, 4)
        or bk not in (32, 64, 128)
    ):
        raise ValueError("Unsupported HC shape or tile")
    wm = 256 // bn
    h = wm * wn * 256 // bk
    bm = wm * r
    if (
        wm * wn > 16
        or bn % (wn * 16)
        or bm % h
        or bn % h
        or (bm + bn) * bk + (16 * bk if c.tail else 8) > 32768
        or c.tail not in (0, 1, 2)
        or (c.tail and 16 % h)
        or c.separate not in (0, 1)
        or c.transpose not in (0, 1)
        or c.cache not in range(7)
        or c.rotate not in range(8)
    ):
        raise ValueError("Unsupported HC staging pattern")
    return m, bn, r, wn, bk, 2 * c.tail + c.separate, c.transpose, c.cache, c.rotate


def compile_kernel(tensors, params, stream):
    args = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    return flyc.compile(_launch, *args, *params, stream, compile_only=True)


_PLANS = {}


def matmul(a, b, cfg):
    m, n, k = projection_shape(a, b)
    if (
        n != 272
        or k != 8192
        or b.stride(0) != 8256
        or any(t.requires_grad and torch.is_grad_enabled() for t in (a, b))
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
        op(a, b, y, *params, stream)
    return y
