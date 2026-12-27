"""Place each 4 by 64 FP8 panel in 256 consecutive bytes."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch


def _panel_layout(k):
    # Physical order is [row group, K group, local row, local K].
    # TODO 1. Count bytes between local rows.
    row_stride = None
    if row_stride is None:
        raise NotImplementedError("Fill in row_stride.")
    # TODO 2. Count bytes between consecutive K panels.
    panel_stride = None
    if panel_stride is None:
        raise NotImplementedError("Fill in panel_stride.")
    return (row_stride, 1, 4 * k, panel_stride)


@flyc.kernel
def _repack_fp8(b: fx.Tensor, packed: fx.Tensor, n: fx.Constexpr, k: fx.Constexpr):
    b_global = fx.rocdl.make_buffer_tensor(b, max_size=False)
    packed_global = fx.rocdl.make_buffer_tensor(packed, max_size=False)
    src_tiles = fx.flat_divide(b_global, (4, 64))
    # Give the physical output the same logical axes as src_tiles.
    layout = fx.make_layout((4, 64, n // 4, k // 64), _panel_layout(k))
    dst_tiles = fx.make_view(fx.get_iter(packed_global), layout)

    # Eight panels per block. A half wave copies one panel.
    panel = fx.block_idx.x * 8 + fx.thread_idx.x // 16
    group = panel // (k // 64)
    chunk = panel % (k // 64)
    src = fx.slice(src_tiles, (None, None, group, chunk))
    dst = fx.slice(dst_tiles, (None, None, group, chunk))
    threads = fx.make_ordered_layout((4, 4), (1, 0))
    values = fx.make_ordered_layout((1, 16), (1, 0))
    tile, tv = fx.make_layout_tv(threads, values)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Uint8)
    owner = fx.make_tiled_copy(atom, tv, tile).get_slice(fx.thread_idx.x % 16)
    source = owner.partition_S(src)
    target = owner.partition_D(dst)
    codes = fx.make_fragment_like(source)
    fx.copy(atom, source, codes)
    fx.copy(atom, codes, target)


@flyc.jit
def _launch_repack_fp8(
    b: fx.Tensor, packed: fx.Tensor, n: fx.Constexpr, k: fx.Constexpr, stream: fx.Stream
):
    _repack_fp8(b, packed, n, k).launch(
        grid=(fx.ceildiv(n * k, 2048), 1, 1), block=(128, 1, 1), stream=stream
    )


_compiled = {}


def repack_fp8(b, *, out=None):
    """Return uint8 [N//4,K//64,4,64] panels with unchanged E4M3FN codes."""
    if b.ndim != 2 or b.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError("expected [N,K] E4M3FN or uint8 codes")
    if not b.is_cuda or not b.is_contiguous() or b.data_ptr() % 16:
        raise ValueError("expected contiguous, 16-byte aligned GPU weights")
    n, k = b.shape
    if not 0 < b.numel() < 2**31 or n % 4 or k % 64:
        raise ValueError("require full 4 by 64 panels below 2 GiB")
    if not torch.cuda.get_device_properties(b.device).gcnArchName.startswith("gfx11"):
        raise ValueError("requires a gfx11 GPU")
    shape = (n // 4, k // 64, 4, 64)
    if out is None:
        out = torch.empty(shape, device=b.device, dtype=torch.uint8)
    if (
        out.shape != shape
        or out.device != b.device
        or out.dtype != torch.uint8
        or not out.is_contiguous()
        or out.data_ptr() % 16
    ):
        raise ValueError("expected aligned contiguous uint8 panel storage")
    if (
        b.data_ptr() < out.data_ptr() + out.nbytes
        and out.data_ptr() < b.data_ptr() + b.nbytes
    ):
        raise ValueError("out must not overlap b")
    raw = b.view(torch.uint8)
    key = (b.device, n, k)
    with torch.cuda.device(b.device):
        stream = fx.Stream(torch.cuda.current_stream(b.device))
        if key in _compiled:
            _compiled[key](raw, out, n, k, stream)
        else:
            args = [
                flyc.from_torch_tensor(x, use_32bit_stride=True) for x in (raw, out)
            ]
            _compiled[key] = flyc.compile(_launch_repack_fp8, *args, n, k, stream)
    return out


def solve():
    # Nine panels exercise the last block with a single live half wave.
    n, k = 12, 192
    codes = torch.arange(n * k).to(torch.uint8).view(n, k)
    expected = codes.reshape(3, 4, 3, 64).transpose(1, 2).contiguous()
    storage = torch.full((11, 4, 64), 99, device="cuda", dtype=torch.uint8)
    out = storage[1:-1].view(3, 3, 4, 64)
    assert repack_fp8(codes.cuda(), out=out) is out
    torch.cuda.synchronize()
    actual = out.cpu()
    assert torch.equal(actual, expected)
    assert torch.equal(actual.transpose(1, 2).reshape(n, k), codes)
    assert (storage[[0, -1]] == 99).all().item()
    assert actual[0, 1, 1, 16].item() == 16
    return "B[1,80] = 0x10 at packed byte 336, nine panels round-trip"


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
