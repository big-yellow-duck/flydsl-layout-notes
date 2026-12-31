"""Wave32 exchange from vertical WMMA accumulators to row-major BF16 stores."""

import flydsl.expr as fx


def _bf16(value, rne):
    if rne:
        bits = value.bitcast(fx.Uint32)
        rounded = bits + 0x7FFF + ((bits >> 16) & 1)
        return (rounded >> 16).to(fx.Uint16).bitcast(fx.BFloat16)
    return value.to(fx.BFloat16)


def _exchange(word, distance):
    # XOR 1 and 2 are quad permutations. The width-eight trial adds XOR 4.
    if distance <= 2:
        bits = word.ir_value()
        perm = 0xB1 if distance == 1 else 0x4E
        return fx.Uint32(fx.rocdl.update_dpp(bits.type, bits, bits, perm, 15, 15, True))
    return fx.shuffle_xor(word, distance, 32)


def _swap_word(word, distance):
    bits = word.ir_value()
    perm = 0x4E if distance == 2 else 0x164
    return fx.Uint32(fx.rocdl.update_dpp(bits.type, bits, bits, perm, 15, 15, True))


def _pack(data, lane, width, method):
    # Two lanes begin with two BF16s each from a single column. Exchange
    # words and keep both lower halves in the even lane, both upper in odd.
    words = data.load().bitcast(fx.Uint32)
    reg = fx.make_rmem_tensor(width // 2, fx.Uint32)
    pick = (lane % 2 == 0).select(fx.Int32(0x05040100), fx.Int32(0x03020706))
    for j in fx.range_constexpr(width // 2):
        own = fx.Uint32(words[j])
        pair = _exchange(own, 1)
        reg[j] = fx.Uint32(fx.rocdl.perm_b32(pair, own, pick))
    # Transpose the remaining 32-bit words at successively wider spans.
    for step in fx.range_constexpr(1, width.bit_length() - 1):
        width_now = 1 << step
        right = (lane & width_now) != 0
        for base in fx.range_constexpr(0, width // 2, width_now):
            for offset in fx.range_constexpr(width_now // 2):
                j = base + offset
                lo, hi = reg[j], reg[j + width_now // 2]
                if method == 2:
                    picklo = right.select(fx.Int32(0x07060504), fx.Int32(0x03020100))
                    pickhi = right.select(fx.Int32(0x03020100), fx.Int32(0x07060504))
                    reg[j] = fx.Uint32(
                        fx.rocdl.perm_b32(_swap_word(hi, width_now), lo, picklo)
                    )
                    reg[j + width_now // 2] = fx.Uint32(
                        fx.rocdl.perm_b32(_swap_word(lo, width_now), hi, pickhi)
                    )
                elif method == 1:
                    reg[j] = right.select(_swap_word(hi, width_now), lo)
                    reg[j + width_now // 2] = right.select(
                        hi, _swap_word(lo, width_now)
                    )
                else:
                    recv = _exchange(right.select(lo, hi), width_now)
                    reg[j] = right.select(recv, lo)
                    reg[j + width_now // 2] = right.select(hi, recv)
    packed = fx.make_rmem_tensor(width, fx.BFloat16)
    packed.store(reg.load().bitcast(fx.BFloat16))
    return packed


def vector_write(acc, c, lane, bm, bn, wm, wn, cache, style):
    method = style // 1000
    rne = (style // 100) % 10
    style %= 100
    width = style % 10
    wave = lane // 32
    if style >= 30:
        if method == 2:
            _tiled_write(acc, c, lane, bm, bn, wm, wn, cache, width, rne)
            return
        _direct_write(acc, c, lane, bm, bn, wm, wn, cache, width, rne)
        return
    if style >= 10:
        _tile_write(
            acc, c, lane, bm, bn, wm, wn, cache, width, style >= 20, rne, method
        )
        return
    row = (wave % wm) * 16 + lane % 32 // 16 + 2 * (lane % width)
    column = (wave // wm) * (16 // width) + lane % 16 // width
    slices = fx.flat_divide(c, (1, width))
    store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * width, cache), fx.BFloat16)
    for tile_n in fx.range_constexpr(bn // (16 * wn)):
        for tile_m in fx.range_constexpr(bm // (16 * wm)):
            for start in fx.range_constexpr(0, 8, width):
                raw = fx.make_rmem_tensor(width, fx.BFloat16)
                for j in fx.range_constexpr(width):
                    raw[j] = _bf16(acc[(start + j, tile_m, tile_n)], rne)
                result = raw if width == 1 else _pack(raw, lane, width, method)
                target_row = row + tile_m * 16 * wm + 2 * start
                target_col = column + tile_n * (16 // width) * wn
                dest = fx.slice(slices, (0, None, target_row, target_col))
                fx.copy(store, result, dest)


def _tile_write(acc, c, lane, bm, bn, wm, wn, cache, width, permuted, rne, method):
    wave = lane // 32
    row = (wave % wm) * 16 + lane % 32 // 16
    if permuted:
        tile = (wave // wm) * width + (lane % width)
    else:
        tile = wave // wm + (lane % width) * wn
    column = tile * (16 // width) + lane % 16 // width
    slices = fx.flat_divide(c, (1, width))
    store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * width, cache), fx.BFloat16)
    for tile_n in fx.range_constexpr(0, bn // (16 * wn), width):
        for tile_m in fx.range_constexpr(bm // (16 * wm)):
            for i in fx.range_constexpr(8):
                raw = fx.make_rmem_tensor(width, fx.BFloat16)
                for j in fx.range_constexpr(width):
                    raw[j] = _bf16(acc[(i, tile_m, tile_n + j)], rne)
                packed = _pack(raw, lane, width, method)
                target_row = row + tile_m * 16 * wm + 2 * i
                target_col = column + tile_n * (16 // width) * wn
                dest = fx.slice(slices, (0, None, target_row, target_col))
                fx.copy(store, packed, dest)


def _direct_write(acc, c, lane, bm, bn, wm, wn, cache, width, rne):
    # The B-row permutation (lane, wave, fragment) -> (fragment, lane,
    # wave) makes a sequence of N fragments contiguous within one lane.
    # No DPP, lane exchange, added synchronization or extra LDS.
    wave = lane // 32
    row = (wave % wm) * 16 + lane % 32 // 16
    column = (wave // wm) * 16 + lane % 16
    slices = fx.flat_divide(c, (1, width))
    store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * width, cache), fx.BFloat16)
    for pack in fx.range_constexpr(bn // (16 * wn * width)):
        for tile_m in fx.range_constexpr(bm // (16 * wm)):
            for i in fx.range_constexpr(8):
                raw = fx.make_rmem_tensor(width, fx.BFloat16)
                for j in fx.range_constexpr(width):
                    raw[j] = _bf16(acc[(i, tile_m, pack * width + j)], rne)
                dest = fx.slice(
                    slices,
                    (0, None, row + tile_m * 16 * wm + 2 * i, column + pack * 16 * wn),
                )
                fx.copy(store, raw, dest)


def _tiled_destination(c, lane, wm, wn, width, store):
    # make_tiled_copy_C retains the atom's vertical slot order. Specify the
    # same thread layout, with neighboring N fragments first in value order.
    rows = 16 * wm
    cols = 16 * width * wn
    tv = fx.make_layout(
        ((16, 2, wm, wn), (width, 8)),
        ((rows * width, 1, 16, rows * width * 16), (rows, 2)),
    )
    return fx.make_tiled_copy(store, tv, (rows, cols)).get_slice(lane).partition_D(c)


def _tiled_write(acc, c, lane, bm, bn, wm, wn, cache, width, rne):
    rows = 16 * wm
    cols = 16 * width * wn
    store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * width, cache), fx.BFloat16)
    dst = _tiled_destination(c, lane, wm, wn, width, store)
    frag = fx.make_fragment_like(dst)
    for pack in fx.range_constexpr(bn // cols):
        for tm in fx.range_constexpr(bm // rows):
            for i in fx.range_constexpr(8):
                for j in fx.range_constexpr(width):
                    frag[((j, i), tm, pack)] = _bf16(
                        acc[(i, tm, pack * width + j)], rne
                    )
    fx.copy(store, frag, dst)
