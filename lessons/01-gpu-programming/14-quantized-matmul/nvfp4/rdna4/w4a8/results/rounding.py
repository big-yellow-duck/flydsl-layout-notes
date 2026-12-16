"""Exercise all BF16 significands near E4M3 rounding boundaries."""

import argparse

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.nvfp4.rdna4.activation import quantize_or_dot


@torch.inference_mode()
def main(width):
    # At larger exponent gaps the scaled magnitude rounds to zero.
    mantissa = torch.arange(128, 256, device="cuda", dtype=torch.float64)
    gap = torch.arange(0, 21, device="cuda", dtype=torch.float64)
    count = 0
    for first in range(-10, 128, 8):
        exponents = torch.arange(
            first, min(first + 8, 128), device="cuda", dtype=torch.float64
        )
        peak = mantissa[None, :] * torch.exp2(exponents[:, None] - 7)
        values = (
            torch.exp2(exponents[:, None, None] - gap[None, :, None] - 7)
            * mantissa[None, None, :]
        )
        values = (
            torch.minimum(peak[:, :, None], values.flatten(1)[:, None, :])
            .flatten(0, 1)
            .bfloat16()
        )
        x = torch.zeros((len(values), 8192), device="cuda", dtype=torch.bfloat16)
        x[:, : values.size(1)] = values
        x[:, 4096:] = -x[:, :4096]
        ref, scales = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        y, t = quantize_or_dot(x, None, None, None, x, width, 0)
        assert torch.equal(t, scales.flatten())
        assert torch.equal(y.view(torch.uint8), ref.view(torch.uint8)), (
            first,
            int((y != ref).sum()),
            int((y.view(torch.uint8) != ref.view(torch.uint8)).sum()),
        )
        count += x.numel()
    print("exact", count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=(16, 32, 64, 128), default=32)
    main(parser.parse_args().width)
