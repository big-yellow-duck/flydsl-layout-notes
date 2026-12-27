"""Expand four E4M3FN codes with byte lookups."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr.typing import Vector


def _perm(hi, lo, indices):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(indices))
    )


def _expand(word):
    # Per-byte addition cannot carry across bytes (127 + 8 < 256).
    # Select table entries 0..7 for the short exponent-zero cases.
    mag = word & 0x7F7F7F7F
    idx = mag + (word & 0x08080808)
    # Indices >= 13 yield FF, the identity after complementing the correction.
    # The least-significant byte in the second source is entry zero.
    hi_fix = _perm(0xFFFFFFFF, 0xF8F8F8C3, idx)
    lo_fix = _perm(0xEFDF8FBF, 0x0F5FEFFF, idx)
    # Rebase by 127 - 7. Four fraction/exponent bits live in the low byte.
    normal_hi = ((word >> 4) & 0x07070707) + 0x3C3C3C3C
    hi = normal_hi ^ (word & fx.Uint32(0x80808080)) ^ hi_fix ^ fx.Uint32(0xFFFFFFFF)
    lo = ((word << 4) & fx.Uint32(0xF0F0F0F0)) ^ lo_fix ^ fx.Uint32(0xFFFFFFFF)
    # 0x7f and 0xff carry a NaN. Force exponent 255 and retain the nonzero mantissa.
    invalid = (mag + 0x01010101) & fx.Uint32(0x80808080)
    hi = hi | (invalid - (invalid >> 5))
    return _perm(hi, lo, 0x05010400), _perm(hi, lo, 0x07030602)


@flyc.kernel
def _expand_fp8(
    b: fx.Tensor,
    w: fx.Tensor,
):
    # Flatten the contiguous rows. One thread owns 16 adjacent K positions.
    b_global = fx.rocdl.make_buffer_tensor(b, max_size=False)
    w_global = fx.rocdl.make_buffer_tensor(w, max_size=False)
    b_tiles = fx.flat_divide(b_global, (128, 16))
    w_tiles = fx.flat_divide(w_global, (128, 16))
    block = fx.block_idx.x
    source = fx.slice(b_tiles, (None, None, block, 0))
    target = fx.slice(w_tiles, (None, None, block, 0))
    # Same ownership for the 128-bit read and the two 128-bit writes.
    threads = fx.make_layout((128, 1), (1, 0))
    values = fx.make_layout((1, 16), (0, 1))
    tile, tv = fx.make_layout_tv(threads, values)
    load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Uint8)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
    reader = fx.make_tiled_copy(load, tv, tile).get_slice(fx.thread_idx.x)
    writer = fx.make_tiled_copy(store, tv, tile).get_slice(fx.thread_idx.x)
    src = reader.partition_S(source)
    dst = writer.partition_D(target)
    codes = fx.make_rmem_tensor(16, fx.Uint8)
    decoded = fx.make_rmem_tensor(16, fx.BFloat16)
    src_fragment = fx.make_fragment_like(src)
    dst_fragment = fx.make_fragment_like(dst)
    fx.copy(load, src, src_fragment)
    codes.store(src_fragment.load())
    words = codes.load().bitcast(fx.Uint32)
    pairs = []
    for i in fx.range_constexpr(4):
        left, right = _expand(words[i])
        pairs.extend([left, right])
    decoded.store(Vector.from_elements(pairs, fx.Uint32).bitcast(fx.BFloat16))
    dst_fragment.store(decoded.load())
    fx.copy(store, dst_fragment, dst)


@flyc.jit
def _launch_expand_fp8(
    b: fx.Tensor,
    w: fx.Tensor,
    count: fx.Constexpr,
    stream: fx.Stream,
):
    _expand_fp8(b, w).launch(
        grid=(fx.ceildiv(count, 128 * 16), 1, 1), block=(128, 1, 1), stream=stream
    )


_compiled = {}


def expand_fp8(b, *, out=None):
    """Convert contiguous [N,K] E4M3FN rows to unscaled BF16 on gfx11."""
    if b.ndim != 2 or b.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError("expected [N,K] E4M3FN or uint8 codes")
    if not b.is_cuda or not b.is_contiguous() or b.data_ptr() % 16:
        raise ValueError("expected contiguous, 16-byte aligned GPU weights")
    if not 0 < b.numel() < 2**30 or b.shape[1] % 16:
        raise ValueError("require full K16 groups and a nonempty output below 2 GiB")
    if not torch.cuda.get_device_properties(b.device).gcnArchName.startswith("gfx11"):
        raise ValueError("requires a gfx11 GPU")
    if out is None:
        out = torch.empty(b.shape, dtype=torch.bfloat16, device=b.device)
    if (
        out.shape != b.shape
        or out.device != b.device
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or out.data_ptr() % 16
    ):
        raise ValueError("expected aligned contiguous BF16 out matching the weights")
    if (
        b.data_ptr() < out.data_ptr() + out.nbytes
        and out.data_ptr() < b.data_ptr() + b.nbytes
    ):
        raise ValueError("out must not overlap b")
    count = b.numel()
    raw, dest = b.view(torch.uint8).view(-1, 16), out.view(-1, 16)
    key = (b.device, count)
    with torch.cuda.device(b.device):
        stream = fx.Stream(torch.cuda.current_stream(b.device))
        if key in _compiled:
            _compiled[key](raw, dest, count, stream)
        else:
            args = [
                flyc.from_torch_tensor(x, use_32bit_stride=True) for x in (raw, dest)
            ]
            _compiled[key] = flyc.compile(_launch_expand_fp8, *args, count, stream)
    return out


def solve():
    # The last block has just one live K16. Check both signs of zero by bits.
    codes = torch.arange(129 * 16).to(torch.uint8).reshape(129, 16)
    expected = codes.view(torch.float8_e4m3fn).float().bfloat16()
    storage = torch.full((131, 16), -99, dtype=torch.bfloat16, device="cuda")
    out = storage[1:-1]
    assert expand_fp8(codes.cuda(), out=out) is out
    actual = out.cpu()
    finite = ~expected.isnan()
    assert torch.equal(actual.isnan(), expected.isnan())
    assert torch.equal(
        actual[finite].view(torch.int16), expected[finite].view(torch.int16)
    )
    assert (storage[[0, -1]] == -99).all().item()
    assert actual[0, 1].item() == 2**-9
    return "all 256 E4M3FN codes, signed zero and output guards checked"


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
