"""gfx1151 GDN/QSA when vLLM uses WMMA and wvSplitK in the same layer.

The weight cap affects only the wide matrix for 2 to 5 TP1 rows. Keep a
uniform block size, but use a full-K WMMA tile on the large projection
and a separate wvSplitK-order dot per wave on the auxiliary projection.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx

from lab1100.rdna_linear.paired import Plan, _wmma
from lab1100.rdna_linear.projection import _projection_at, WMMAScheduleConfig
from lab1100.rdna_linear.row_dot import _row_dot_at, _row_parameters, RowDotConfig


@flyc.kernel
def _gdn_pair_hybrid(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    other: fx.Tensor,
    out: fx.Tensor,
    PARAMS: fx.Constexpr,
    MAIN: fx.Constexpr,
    SMALL: fx.Constexpr,
    ORDER: fx.Constexpr,
    WAVES: fx.Constexpr,
):
    gid = fx.block_idx.x
    if fx.const_expr(ORDER == 0):
        use_dot = gid >= MAIN
        idx = gid
        aux = gid - MAIN
    elif fx.const_expr(ORDER == 1):
        use_dot = gid < SMALL
        idx = gid - SMALL
        aux = gid
    else:
        # At each ratio crossing the auxiliary path takes the next block.
        before = gid * SMALL // (MAIN + SMALL)
        use_dot = (gid + 1) * SMALL // (MAIN + SMALL) > before
        idx = gid - before
        aux = before
    if use_dot:
        wave = fx.thread_idx.x // 32
        _row_dot_at(a, other, out, *PARAMS[1], aux * WAVES + wave)
    else:
        _projection_at(a, b, c, *PARAMS[0], idx)


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    other: fx.Tensor,
    out: fx.Tensor,
    KIND: fx.Constexpr,
    PARAMS: fx.Constexpr,
    MAIN: fx.Constexpr,
    SMALL: fx.Constexpr,
    ORDER: fx.Constexpr,
    THREADS: fx.Constexpr,
    stream: fx.Stream,
):
    _gdn_pair_hybrid(
        a, b, c, other, out, PARAMS, MAIN, SMALL, ORDER, THREADS // 32
    ).launch(grid=(MAIN + SMALL, 1, 1), block=(THREADS, 1, 1), stream=stream)


class HybridPlan(Plan):
    def compile(self, ts, stream, *, compile_only=False):
        ts = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in ts]
        return flyc.compile(_launch, *ts, *self.args, stream, compile_only=compile_only)


def prepare(shape, spec):
    m, n, aux, k, pitch, p2 = shape
    order = spec["order"]
    cfg = spec["config"]
    if not (
        2 <= m <= 5
        and (n, aux) in ((12288, 64), (9216, 640))
        and k == 2048
        and pitch == p2 == 2112
        and type(order) is int
        and (order in (0, 1) or (aux == 64 and order == 2))
        and set(cfg) == {"kernel", "main", "auxiliary"}
        and cfg["kernel"] == "hybrid_pair"
        and all(
            type(v) is int for key in ("main", "auxiliary") for v in cfg[key].values()
        )
    ):
        raise ValueError("Unsupported hybrid projection")
    mat = WMMAScheduleConfig(**cfg["main"])
    dot = RowDotConfig(**cfg["auxiliary"])
    _, primary, bm, bn, bk, waves = _wmma(m, k, mat, n)
    secondary, j = _row_parameters(m, aux, k, dot)
    if bm != 16 or n % bn or aux % (j * waves) or mat.rotate or dot.reduction != 4:
        raise ValueError("Invalid hybrid projection geometry")
    return HybridPlan(
        shape,
        (7, (primary, secondary), n // bn, aux // (j * waves), order, 32 * waves),
        bk,
        min(bn, aux),
        True,
    )
