"""Check the BF16 row maximum and FP8 packing against vLLM at E4M3 midpoints."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.nvfp4.rdna4.activation import _pack, _row_scale


@flyc.kernel
def _convert(x: fx.Tensor, y: fx.Tensor, tokens: fx.Tensor):
    t = fx.thread_idx.x
    row = fx.block_idx.x
    lds = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    scratch = (
        fx.SharedAllocator()
        .allocate(fx.Array[fx.Float32, 8, 16])
        .peek()
        .view(fx.make_layout(8, 1))
    )
    start = row * 8192 + t * 32
    src = fx.make_view(fx.get_iter(x) + start, fx.make_layout(32, 1))
    vec = fx.make_fragment_like(src)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy(128), fx.BFloat16), src, vec)
    scale = _row_scale(vec, 8, scratch, lds, 32, 1, 8)
    packed = _pack(vec, scale, 32, True)
    dest = fx.make_view(fx.get_iter(y) + start // 4, fx.make_layout(8, 1))
    dest.store(packed.load().bitcast(fx.Int32))
    if t == 0:
        tokens[row] = scale


@flyc.jit
def _launch(x: fx.Tensor, y: fx.Tensor, tokens: fx.Tensor, stream: fx.Stream):
    _convert(x, y, tokens).launch(
        grid=(fx.get_scalar(x.shape[0]), 1, 1), block=(256, 1, 1), stream=stream
    )


@torch.inference_mode()
def main():
    # The scale floor is active below 2**-9. At gaps above 20 even the
    # largest normalized quotient rounds to zero in E4M3.
    mant = torch.arange(128, 256, device="cuda", dtype=torch.float64)
    gap = torch.arange(21, device="cuda", dtype=torch.float64)
    compiled = None
    stream = fx.Stream(torch.cuda.current_stream())
    count = 0
    for first in range(-10, 128, 8):
        exp = torch.arange(
            first, min(first + 8, 128), device="cuda", dtype=torch.float64
        )
        peak = mant[None, :] * torch.exp2(exp[:, None] - 7)
        values = mant[None, None, :] * torch.exp2(
            exp[:, None, None] - gap[None, :, None] - 7
        )
        values = torch.minimum(peak[:, :, None], values.flatten(1)[:, None, :]).flatten(
            0, 1
        )
        x = torch.zeros((len(values), 8192), device="cuda", dtype=torch.bfloat16)
        x[:, : values.shape[1]] = values.bfloat16()
        x[:, 4096:] = -x[:, :4096]
        ref, scales = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        out = torch.empty_like(ref).view(torch.int32).flatten()
        tokens = torch.empty(len(x), dtype=torch.float32, device="cuda")
        if compiled is None:
            args = [
                flyc.from_torch_tensor(t, use_32bit_stride=True).mark_shape_dynamic(0)
                for t in (x, out, tokens)
            ]
            compiled = flyc.compile(_launch, *args, stream)
        else:
            compiled(x, out, tokens, stream)
        assert torch.equal(tokens, scales.flatten()), first
        assert torch.equal(
            out.view(torch.uint8).reshape_as(x), ref.view(torch.uint8)
        ), first
        count += x.numel()
    print("exact", count)


if __name__ == "__main__":
    main()
