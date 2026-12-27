"""Use FP16 as a bridge from E4M3FN to unscaled BF16."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch


def _one(code):
    # A half has one extra exponent bit and seven more fraction bits.
    x = code.to(fx.Uint32)
    magnitude = x & 127
    # TODO 1. Place the sign and magnitude into the FP16 word.
    half_bits = None
    if half_bits is None:
        raise NotImplementedError("Fill in half_bits.")
    half = half_bits.to(fx.Uint16).bitcast(fx.Float16)  # noqa: F841 - used in TODO 2
    # TODO 2. Correct the bias difference in FP32.
    value = None
    if value is None:
        raise NotImplementedError("Fill in value.")
    return (magnitude == 127).select(fx.Float32(float("nan")), value).to(fx.BFloat16)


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
    for i in fx.range_constexpr(16):
        decoded[i] = _one(codes[i])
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
    torch.cuda.synchronize()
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
