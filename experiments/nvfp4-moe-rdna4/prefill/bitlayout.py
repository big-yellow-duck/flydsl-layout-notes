"""Pack two exact E2M1 values into one byte with the low value ready for FP8."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from repack import prepare

PLAIN = (1, 0)


def unpack_byte(word):
    return word & 0x9C, ((word << 2) & 0x8C) | ((word >> 2) & 0x10)


def encode_byte(word):
    return (
        ((word & 7) << 2)
        | ((word & 8) << 4)
        | ((word >> 4) & 3)
        | (word & 0x40)
        | ((word >> 2) & 0x20)
    )


def validate():
    """Bitwise bijection and exact conversion even for either signed zero."""
    mag = (0.0, 0.5, 1, 1.5, 2, 3, 4, 6)
    source = torch.arange(256, dtype=torch.int64)
    storage = encode_byte(source)
    assert torch.equal(torch.sort(storage).values, source)
    even, odd = unpack_byte(storage)
    expected = torch.tensor([x / 64 for x in mag] + [-x / 64 for x in mag]).to(
        torch.float8_e4m3fn
    )
    ref = expected.view(torch.uint8)
    assert torch.equal(even.byte(), ref[source % 16])
    assert torch.equal(odd.byte(), ref[source // 16])


@flyc.kernel
def _copy_impl(
    x: fx.Tensor,
    y: fx.Tensor,
    WIDTH: fx.Constexpr,
    P: fx.Constexpr,
    Q: fx.Constexpr,
    RECODE: fx.Constexpr,
    WRITE: fx.Constexpr,
    NT: fx.Constexpr,
):
    tid = fx.block_idx.x * NT + fx.thread_idx.x
    columns = WIDTH // 16
    packets = Q // 16
    chunk = tid % (P * columns)
    base = tid // (P * columns) * (P * columns)
    if fx.const_expr(WRITE):
        row = chunk // packets % P
        col = chunk // (P * packets) * packets + chunk % packets
        read = base + row * columns + col
        dst = tid
    else:
        row = chunk // columns
        col = chunk % columns
        read = tid
        dst = base + col // packets * (P * packets) + row * packets + col % packets
    if tid < fx.get_scalar(x.shape) // 16:
        copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Uint8)
        reg = fx.make_rmem_tensor(16, fx.Uint8)
        a = fx.flat_divide(x, (16,))
        b = fx.flat_divide(y, (16,))
        fx.copy(copy, fx.slice(a, (None, read)), reg)
        if fx.const_expr(RECODE):
            old = reg.load().bitcast(fx.Uint32)
            mapped = fx.make_rmem_tensor(4, fx.Uint32)
            for j in fx.range_constexpr(4):
                word = fx.Uint32(old[j])
                mapped[j] = (
                    ((word & 0x07070707) << 2)
                    | ((word & 0x08080808) << 4)
                    | ((word >> 4) & 0x03030303)
                    | (word & 0x40404040)
                    | ((word >> 2) & 0x20202020)
                )
            reg.store(mapped.load().bitcast(fx.Uint8))
        fx.copy(copy, reg, fx.slice(b, (None, dst)))


@flyc.jit
def _launch_copy_impl(
    x,
    y,
    WIDTH: fx.Constexpr,
    P: fx.Constexpr,
    Q: fx.Constexpr,
    RECODE: fx.Constexpr,
    WRITE: fx.Constexpr,
    NT: fx.Constexpr,
    stream: fx.Stream,
):
    blocks = fx.ceildiv(fx.get_scalar(x.shape), NT * 16)
    _copy_impl(x, y, WIDTH, P, Q, RECODE, WRITE, NT).launch(
        grid=(blocks, 1, 1), block=(NT, 1, 1), stream=stream
    )


def transfer(x, out, panel, *, recode=False, write=False, nt=256):
    p, q = panel
    width = x.size(-1)
    size = q // 2 if q else width
    assert x.dtype == out.dtype == torch.uint8 and x.size() == out.size()
    assert x.is_contiguous() and out.is_contiguous() and x.data_ptr() != out.data_ptr()
    assert x.size(1) % p == width % size == size % 16 == 0
    _launch_copy_impl(
        x.view(-1),
        out.view(-1),
        width,
        p,
        size,
        recode,
        write,
        nt,
        fx.Stream(torch.cuda.current_stream()),
    )


def mode(tile, method):
    if not method:
        return tile
    if len(tile) == 7:
        assert not (tile[6] >> 70 & 7)
        return *tile[:6], tile[6] | method << 70
    m, a, b, c = tile
    if m >= 16:
        assert a >= 100 and not ((a - 100) >> 26 & 7)
        return m, a + (method << 26), b, c
    if m == 1 and c >= 0:
        # Plain dot4 keeps the strip width and order in the low bits.
        assert not (c >> 28 & 7)
        return m, a, b, c | (method << 28)
    assert m <= 1 and (c < 0 or m == 0 and c > 0) and not ((abs(c) - 1) >> 28 & 7)
    return m, a, b, c + (-1 if c < 0 else 1) * (method << 28)


def with_codes(base, pair, methods):
    gate, down, direct, finish = prepare(base, *pair)
    return mode(gate, methods[0]), mode(down, methods[1]), direct, finish
