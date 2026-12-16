"""Verify every K position through a packed, diagonally scaled NVFP4 projection."""

import argparse

import benchmark as b
import torch
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import select_activation


def check_panels(kernel, pairs=False):
    # Shift a rectangular diagonal across K so every input contributes.
    cases = ((96, 5120, (33, 161, 481)), (576, 7168, (9, 16)))
    if pairs:
        cases = ((96, 5120, (456, 479, 512, 2688, 2703, 4097)),)
    for n, k, sizes in cases:
        d = torch.arange(n, device="cuda")
        values = torch.tensor([0.5, 1.0, 2.0, 4.0], device="cuda")
        groups = torch.arange(k // 16, device="cuda")
        scales = values[(d[:, None] + groups[None, :]) % 4].to(b.FP8)
        for start in range(0, k, n):
            src = (d + start) % k
            w = torch.zeros((n, k // 2), device="cuda", dtype=torch.uint8)
            w[d, src // 2] = (2 << (4 * (src % 2))).byte()
            layer = torch.nn.Module()
            layer.weight = torch.nn.Parameter(w, requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(scales.clone(), requires_grad=False)
            layer.weight_global_scale = torch.ones((), device="cuda")
            kernel.process_weights_after_loading(layer)
            diagonal = values[(d + src // 16) % 4]
            for m in sizes:
                x = torch.randn(m, k, device="cuda", dtype=b.BF16)
                x[0].zero_()
                x[1].mul_(2**-16)
                x[2].fill_(1.3671875)
                x[2, 0] = 1.53125
                a, scale = b.ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                ref = (a.float()[:, src] * diagonal * scale.reshape(m, 1)).to(b.BF16)
                y = kernel.apply_weights(layer, x)
                torch.testing.assert_close(y, ref, atol=0, rtol=0)
        print(n, k, sizes, "exact", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eight",
        action="store_true",
        help="Replay the original five widths before K=8192 was fused",
    )
    sizes = (3072, 3840, 4096, 5120, 6144)
    parser.add_argument(
        "--tiles", action="store_true", help="Include two-tile WMMA schedules"
    )
    parser.add_argument(
        "--narrow", action="store_true", help="Include K=7168 in the eight-row checks"
    )
    parser.add_argument(
        "--panels",
        action="store_true",
        help="Check every K position on the narrow fused paths",
    )
    parser.add_argument(
        "--pairs",
        action="store_true",
        help="Test the BA projection at both fusion boundaries",
    )
    args = parser.parse_args()
    if args.narrow:
        sizes += (7168,)
    if not args.eight:
        sizes += (8192,)
    torch.manual_seed(413)
    kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
    if args.pairs:
        return check_panels(kernel, pairs=True)
    if args.panels:
        check_panels(kernel)
        return
    for k in sizes:
        layer = torch.nn.Module()
        w = torch.zeros((k, k // 2), device="cuda", dtype=torch.uint8)
        d = torch.arange(k, device="cuda")
        # Code 2 is +1. Even and odd indices occupy opposite nibbles.
        w[d, d // 2] = (2 << (4 * (d % 2))).byte()
        layer.weight = torch.nn.Parameter(w, requires_grad=False)
        # Distinct powers of two expose byte-order errors without rounding.
        values = torch.tensor([0.5, 1.0, 2.0, 4.0], device="cuda")
        groups = torch.arange(k // 16, device="cuda")
        s = values[(d[:, None] + groups[None, :]) % 4].to(b.FP8)
        diagonal = values[(d + d // 16) % 4]
        layer.weight_scale = torch.nn.Parameter(s, requires_grad=False)
        layer.weight_global_scale = torch.ones((), device="cuda")
        kernel.process_weights_after_loading(layer)
        two_tiles = args.tiles and k in (3072, 3840, 4096)
        for m in range(3, 17 if two_tiles else 9):
            width, columns = select_activation(m, k, k)
            assert columns == (16 if m <= 8 else 32) and width > 16
            rows = torch.arange(m, device="cuda")
            for lane in range(4):
                x = torch.randn((m, k), device="cuda", dtype=b.BF16)
                # Rotate the peak among the K8 owners in the final wave.
                x[rows, k - 32 + lane * 8 + rows % 8] = -32
                x[0].zero_()
                x[1].mul_(2**-16)
                a, scale = b.ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                expected = (a.float() * diagonal * scale.reshape(m, 1)).to(b.BF16)
                y = kernel.apply_weights(layer, x)
                torch.testing.assert_close(y, expected, atol=0, rtol=0)
        print(k, "exact", flush=True)


if __name__ == "__main__":
    main()
