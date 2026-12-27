"""RDNA 3 decoder controls for aligned, valid routes from measure.py only."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

# All controls start with the same expert-major checkpoint.
ARITH, REGISTER, PALETTE, SPLIT, WEIGHTS, SCALES, BOTH, DENSE = range(8)


def _read(vector, index, dtype):
    source = fx.slice(fx.flat_divide(vector, (1,)), (None, index))
    reg = fx.make_fragment_like(source)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy32b(), dtype), source, reg)
    return dtype(reg[0])


def _decode_e4m3_scale(b_scale_byte):
    """Decode E4M3FN scale bits into FP32, including subnormals and NaN."""
    magnitude = (b_scale_byte & 127).to(fx.Uint32)
    normal_bits = fx.Uint32(0x3C000000) + (magnitude << 20)
    subnormal = (magnitude & 7).to(fx.Float32) * (2.0**-9)
    bits = (magnitude < 8).select(subnormal.bitcast(fx.Uint32), normal_bits)
    sign = (b_scale_byte.to(fx.Uint32) & 128) << 24
    bits = (magnitude == 127).select(fx.Uint32(0x7FC00000), bits | sign)
    return bits.bitcast(fx.Float32)


def _value(code):
    # Codes 2..7 advance by half an FP32 exponent field.
    # Zero and 0.5 need explicit encodings.
    normal = fx.Uint32(0x3F000000) + ((code & 7) << 22)
    small = ((code & 7) == 1).select(fx.Uint32(0x3F000000), normal)
    magnitude = ((code & 7) == 0).select(fx.Uint32(0), small)
    return (magnitude | ((code & 8) << 28)).bitcast(fx.Float32)


def _lookup(word):
    # The selected byte supplies FP32 bits 29:22 of the magnitude.
    low, high = fx.Uint32(0xFFFEFC00), fx.Uint32(0x03020100)
    even_codes = word & 0x07070707
    odd_codes = (word >> 4) & 0x07070707
    return (
        fx.Uint32(fx.rocdl.perm_b32(high, low, even_codes)),
        fx.Uint32(fx.rocdl.perm_b32(high, low, odd_codes)),
    )


def _lookup_value(word, magnitudes, slot):
    code = (word >> (4 * slot)) & 15
    byte = (magnitudes[slot % 2] >> (8 * (slot // 2))) & 255
    return ((byte << 22) | ((code & 12) << 28)).bitcast(fx.Float32)


def _permute(hi, lo, selector):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(selector))
    )


def _decode_word(word, palette, split):
    # Interleave the two nibble streams into selectors for four adjacent K.
    decoded = fx.make_rmem_tensor(4, fx.Uint32)
    for half in fx.range_constexpr(2):
        if split:
            codes = word >> (4 * half)
        else:
            codes = _permute(word >> 4, word, 0x05010400 + half * 0x02020202)
        indices = codes & 0x07070707
        low = _permute(palette[1], palette[0], indices)
        signs = (codes << 4) & 0x80808080
        high = _permute(palette[3], palette[2], indices) ^ signs
        decoded[2 * half] = _permute(high, low, 0x05010400)
        decoded[2 * half + 1] = _permute(high, low, 0x07030602)
    return decoded.load().bitcast(fx.BFloat16)


@flyc.kernel
def _palette_impl(
    factors: fx.Tensor,
    routes: fx.Tensor,
    table: fx.Tensor,
    E: fx.Constexpr,
):
    route = fx.block_idx.x
    expert = _read(routes, route, fx.Int32)
    safe = ((expert >= 0) & (expert < E)).select(expert, 0)
    factor = _read(factors, safe, fx.Float32)
    key = fx.thread_idx.x
    scale = _decode_e4m3_scale(key)
    level = scale * factor
    values = fx.make_rmem_tensor(8, fx.BFloat16)
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    for i in fx.range_constexpr(8):
        values[i] = (level * levels[i]).to(fx.BFloat16)
    pairs = values.load().bitcast(fx.Uint32)
    registers = fx.make_rmem_tensor(4, fx.Int32)
    for j in fx.range_constexpr(2):
        low = _permute(pairs[2 * j + 1], pairs[2 * j], 0x06040200)
        high = _permute(pairs[2 * j + 1], pairs[2 * j], 0x07050301)
        registers[j] = low.bitcast(fx.Int32)
        registers[j + 2] = high.bitcast(fx.Int32)
    rows = fx.flat_divide(table, (1, 1, 4))
    dest = fx.slice(rows, (0, 0, None, route, key, 0))
    fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), registers, dest)


def _dot_bf16_pair(left, right, acc):
    pair_type = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair_type, fx.Uint32(left).ir_value())
    right = llvm.bitcast(pair_type, fx.Uint32(right).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


def _spread(x):
    return (x & 15) | ((x & 0xF0) << 4) | ((x & 0xF00) << 8) | ((x & 0xF000) << 12)


@flyc.kernel
def _prepare_impl(
    w: fx.Tensor,
    s: fx.Tensor,
    ids: fx.Tensor,
    pw: fx.Tensor,
    ps: fx.Tensor,
    K: fx.Constexpr,
    method: fx.Constexpr,
):
    # One lane copies one selected row's K64 window. N and K are multiples of 64.
    route = fx.block_idx.y
    e = _read(ids, route, fx.Int32).to(fx.Int64)
    lane = fx.block_idx.x * 64 + fx.thread_idx.x
    row = lane // (K // 64)
    col = lane % (K // 64)
    if fx.const_expr(method != SCALES):
        src = fx.flat_divide(fx.slice(w, (e, None, None)), (1, 16))
        dst = fx.slice(pw, (route, row // 64, col, row % 64, None))
        if fx.const_expr(method == SPLIT):
            # Here the physical layout remains row-major across the K64 windows.
            dst = fx.slice(pw, (route, row // 64, row % 64, col, None))
        spans = fx.flat_divide(dst, (16,))
        atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Uint8)
        buf = fx.make_rmem_tensor(16, fx.Uint8)
        for j in fx.range_constexpr(2):
            fx.copy(atom, fx.slice(src, (0, None, row, col * 2 + j)), buf)
            if fx.const_expr(method == SPLIT):
                words = buf.load().bitcast(fx.Uint32)
                converted = fx.make_rmem_tensor(4, fx.Uint32)
                for i in fx.range_constexpr(4):
                    word = fx.Uint32(words[i])
                    converted[i] = _spread(word) | (_spread(word >> 16) << 4)
                buf.store(converted.load().bitcast(fx.Uint8))
            fx.copy(atom, buf, fx.slice(spans, (None, j)))
    if fx.const_expr(method == SCALES or method == BOTH):
        src_s = fx.flat_divide(fx.slice(s, (e, None, None)), (1, 4))
        atom_s = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Uint8)
        key = fx.make_rmem_tensor(4, fx.Uint8)
        fx.copy(atom_s, fx.slice(src_s, (0, None, row, col)), key)
        fx.copy(
            atom_s,
            key,
            fx.slice(
                fx.flat_divide(ps, (1, 1, 1, 1, 4)),
                (0, 0, 0, 0, None, route, row // 64, col, row % 64, 0),
            ),
        )


def _decode(w, s, factors, ids, table, pw, ps, route, row, group, width, method):
    e = _read(ids, route, fx.Int32)
    index = e.to(fx.Int64)
    first = group * width
    if method in (WEIGHTS, BOTH, SPLIT):
        if method == SPLIT:
            b = fx.slice(pw, (route, row // 64, row % 64, first // 64, None))
        else:
            b = fx.slice(pw, (route, row // 64, first // 64, row % 64, None))
        src = fx.slice(fx.flat_divide(b, (width // 2,)), (None, (first % 64) // width))
    else:
        view = fx.flat_divide(fx.slice(w, (index, None, None)), (1, width // 2))
        src = fx.slice(view, (0, None, row, group))
    if method in (SCALES, BOTH):
        keys = fx.slice(ps, (route, row // 64, first // 64, row % 64, None))
        key_src = fx.slice(fx.flat_divide(keys, (1,)), (None, (first % 64) // 16))
    else:
        blocks = fx.flat_divide(fx.slice(s, (index, None, None)), (1, 1))
        key_src = fx.slice(blocks, (0, None, row, first // 16))
    data = fx.make_fragment_like(src)
    key_reg = fx.make_fragment_like(key_src)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy(width * 4), fx.Uint8), src, data)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy8b(), fx.Uint8), key_src, key_reg)
    key = fx.Uint8(key_reg[0]).to(fx.Uint32)
    words = data.load().bitcast(fx.Uint32)
    values = fx.make_rmem_tensor(width, fx.BFloat16)
    if method >= PALETTE:
        entry = fx.slice(
            fx.flat_divide(table, (1, 1, 4)), (0, 0, None, route, key.to(fx.Int32), 0)
        )
        bank = fx.make_fragment_like(entry)
        fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), entry, bank)
        colors = bank.load().bitcast(fx.Uint32)
        for j in fx.range_constexpr(width // 8):
            decoded = _decode_word(fx.Uint32(words[j]), colors, method == SPLIT)
            for i in fx.range_constexpr(8):
                values[j * 8 + i] = decoded[i]
    else:
        level = _decode_e4m3_scale(key) * _read(factors, e, fx.Float32)
        for j in fx.range_constexpr(width // 8):
            word = fx.Uint32(words[j])
            if method == REGISTER:
                mags = _lookup(word)
            for i in fx.range_constexpr(8):
                if method == REGISTER:
                    value = _lookup_value(word, mags, i)
                else:
                    value = _value((word >> (4 * i)) & 15)
                values[j * 8 + i] = (value * level).to(fx.BFloat16)
    return values


@flyc.kernel
def _expand_impl(
    w: fx.Tensor,
    s: fx.Tensor,
    f: fx.Tensor,
    ids: fx.Tensor,
    table: fx.Tensor,
    pw: fx.Tensor,
    ps: fx.Tensor,
    out: fx.Tensor,
    K: fx.Constexpr,
    width: fx.Constexpr,
    method: fx.Constexpr,
):
    route = fx.block_idx.y
    lane = fx.block_idx.x * 128 + fx.thread_idx.x
    row = lane // (K // width)
    group = lane % (K // width)
    values = _decode(w, s, f, ids, table, pw, ps, route, row, group, width, method)
    spans = fx.flat_divide(values, (8,))
    dst = fx.flat_divide(out, (1, 1, 8))
    atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    for j in fx.range_constexpr(width // 8):
        fx.copy(
            atom,
            fx.slice(spans, (None, j)),
            fx.slice(dst, (0, 0, None, route, row, group * (width // 8) + j)),
        )


def _k16(tensor, row, group):
    tiles = fx.flat_divide(tensor, (1, 8))
    fragment = fx.make_rmem_tensor(16, fx.BFloat16)
    atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    halves = fx.flat_divide(fragment, (8,))
    for h in fx.range_constexpr(2):
        fx.copy(
            atom,
            fx.slice(tiles, (0, None, row, 2 * group + h)),
            fx.slice(halves, (None, h)),
        )
    return fragment


@flyc.kernel
def _dot_impl(
    w: fx.Tensor,
    s: fx.Tensor,
    f: fx.Tensor,
    ids: fx.Tensor,
    table: fx.Tensor,
    pw: fx.Tensor,
    ps: fx.Tensor,
    x: fx.Tensor,
    dense: fx.Tensor,
    out: fx.Tensor,
    K: fx.Constexpr,
    method: fx.Constexpr,
):
    # A wave owns one output channel. Each lane consumes a complete K16.
    route = fx.block_idx.y
    row = fx.block_idx.x * 4 + fx.thread_idx.x // 32
    lane = fx.thread_idx.x % 32
    sums = fx.make_rmem_tensor(2, fx.Float32)
    sums.fill(0)
    for group in range(lane, K // 16, 32):
        a = _k16(x, route, group).load().bitcast(fx.Uint32)
        if fx.const_expr(method == DENSE):
            block = _k16(fx.slice(dense, (route, None, None)), row, group)
        else:
            block = _decode(w, s, f, ids, table, pw, ps, route, row, group, 16, method)
        b = block.load().bitcast(fx.Uint32)
        for i in fx.range_constexpr(8):
            sums[i % 2] = _dot_bf16_pair(a[i], b[i], sums[i % 2])
    acc = fx.Float32(sums[0]) + fx.Float32(sums[1])
    for j in fx.range_constexpr(5):
        acc = acc + fx.Float32(fx.shuffle_xor(acc, 1 << j, 32))
    if lane == 0:
        result = fx.make_rmem_tensor(1, fx.Float32)
        result[0] = acc
        dst = fx.slice(fx.flat_divide(out, (1, 1)), (0, None, route, row))
        fx.copy(fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32), result, dst)


@flyc.jit
def _launch(
    w,
    s,
    f,
    ids,
    table,
    pw,
    ps,
    x,
    dense,
    out,
    E: fx.Constexpr,
    N: fx.Constexpr,
    K: fx.Constexpr,
    R: fx.Constexpr,
    width: fx.Constexpr,
    method: fx.Constexpr,
    dot: fx.Constexpr,
    stream: fx.Stream,
):
    if fx.const_expr(PALETTE <= method and method < DENSE):  # noqa: PLR1716 - FlyDSL static condition
        _palette_impl(f, ids, table, E).launch(
            grid=(R, 1, 1), block=(256, 1, 1), stream=stream
        )
    if fx.const_expr(SPLIT <= method and method < DENSE):  # noqa: PLR1716 - FlyDSL static condition
        _prepare_impl(w, s, ids, pw, ps, K, method).launch(
            grid=(N * K // 4096, R, 1), block=(64, 1, 1), stream=stream
        )
    if fx.const_expr(dot):
        _dot_impl(w, s, f, ids, table, pw, ps, x, dense, out, K, method).launch(
            grid=(N // 4, R, 1), block=(128, 1, 1), stream=stream
        )
    else:
        _expand_impl(w, s, f, ids, table, pw, ps, out, K, width, method).launch(
            grid=(N * K // (128 * width), R, 1), block=(128, 1, 1), stream=stream
        )


def candidate(inputs, x, dense, out, width, method, dot):
    w, s, f, ids = inputs
    e, n, k2 = w.shape
    k, r = 2 * k2, len(ids)
    assert n % 64 == k % 64 == 0
    dims = (r, n // 64, k // 64, 64)
    shape = (r, n // 64, 64, k // 64) if method == SPLIT else dims
    pw = w.new_empty((*shape, 32)) if method in (WEIGHTS, BOTH, SPLIT) else w
    ps = s.new_empty((*dims, 4)) if method in (SCALES, BOTH) else s
    table = ids.new_empty((r, 256, 4))
    _launch(
        w,
        s,
        f,
        ids,
        table,
        pw,
        ps,
        x,
        dense,
        out,
        e,
        n,
        k,
        r,
        width,
        method,
        dot,
        fx.Stream(torch.cuda.current_stream()),
    )
